#!/bin/bash
# GRPO on LAION Harbor tasks with SkyRL on one Leonardo node (4 x A100-64GB): SkyRL policy learner (FSDP) + one vLLM engine, Terminus-2
# trials in apptainer sandboxes (bridge server + workers on this node), Harbor verifier reward. Port of lumi_harbor_agentic_train.sbatch.
#
#   source leonardo.env
#   MODEL=$OELLM_SCRATCH/oellm-rl/models/<dir> N_TASKS=4 TRAIN_STEPS=2 sbatch scripts/leonardo_laion_skyrl_train.sbatch
# Setup once (login node): bash scripts/leonardo_skyrl_bootstrap.sh
# TASK_LIST: jsonl with {"task_id": ...} per line; give it the mixed-outcome tasks from analyze_rollout.py for real training.
#SBATCH --job-name=laion-skyrl
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=420G     # includes memory-backed sandbox staging in /dev/shm
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j.%x.out
#SBATCH --error=logs/%j.%x.err
set -euo pipefail

: "${OELLM_SCRATCH:?source leonardo.env first}"
: "${MODEL:?set MODEL=<local model dir>}"
: "${DATASET:=rts-1k-rootless-apptainer}"
: "${N_TASKS:=4}"
: "${SEED:=0}"
: "${MAX_TURNS:=16}"
: "${TEMPERATURE:=1.0}"
: "${MAX_MODEL_LEN:=16384}"
: "${MAX_TOKENS_PER_TURN:=2048}"
: "${N_SAMPLES_PER_PROMPT:=4}"
: "${TRAIN_STEPS:=2}"
: "${POLICY_GPUS:=3}"            # + 1 inference engine = 4 GPUs. The lossless Harbor token path needs NUM_ENGINES=1.
: "${LR:=1.0e-6}"
: "${AGENT_TIMEOUT_SEC:=900}"
: "${CONTROL_ROOT:=${SLURM_SUBMIT_DIR:-$PWD}}"
: "${ROOT:=$OELLM_SCRATCH/oellm-rl}"
: "${TASK_LIST:=$ROOT/laion-validation/rts-1k-leonardo-compatible-all.jsonl}"
: "${LAION_ROOT:=$ROOT/data/laion-ot}"
: "${SKYRL_ROOT:=$ROOT/src/SkyRL}"
: "${HARBOR_LAION_ROOT:=$ROOT/src/harbor-laion}"
: "${HARBOR_LAION_VENV:=$ROOT/venvs/harbor-laion}"   # bridge server/worker (as in the rollout job)
: "${TRAIN_VENV:=$ROOT/venvs/skyrl-harbor}"
: "${SIF_CACHE:=$ROOT/sif-cache-x86_64}"
: "${RESULTS_ROOT:=$ROOT/laion-train}"
: "${CONTAINER:=/leonardo_work/OELLM_prod2026/container_images/post-training-25.10-transformers-olmo3-patch.sif}"
: "${BRIDGE_PORT:=19921}"
: "${WORKERS_PER_NODE:=12}"
: "${BRIDGE_OVERLAY_SIZE_MB:=512}"
: "${STAGING_ROOT:=/dev/shm}"
RUN_ID="${SLURM_JOB_ID:-$$}"
OUT="$RESULTS_ROOT/$DATASET-$RUN_ID"
STAGING_BASE="$STAGING_ROOT/harbor-apptainer-$RUN_ID"
SRC="$LAION_ROOT/$DATASET"
PY="$HARBOR_LAION_VENV/bin/python"
TPY="$TRAIN_VENV/bin/python"
[[ -d "$SRC/tasks" ]] || { echo "no tasks at $SRC/tasks" >&2; exit 1; }
[[ -r "$MODEL/config.json" ]] || { echo "no model at $MODEL" >&2; exit 1; }
[[ -x "$TPY" ]] || { echo "no SkyRL venv at $TRAIN_VENV (run scripts/leonardo_skyrl_bootstrap.sh)" >&2; exit 1; }
mkdir -p "$OUT"/{pack,jobs,service-logs,checkpoints,exports,logs,ray} "$STAGING_BASE" logs

export BRIDGE_AUTH_TOKEN="$("$PY" -c 'import secrets; print(secrets.token_urlsafe(32))')"
export BRIDGE_HOST=127.0.0.1 BRIDGE_PORT WORKERS_PER_NODE SIF_CACHE STAGING_BASE BRIDGE_OVERLAY_SIZE_MB
export BRIDGE_URL="http://127.0.0.1:$BRIDGE_PORT"
export APPTAINER_CONFIGDIR="$OUT/apptainer-config" PYTHONUNBUFFERED=1
mkdir -p "$APPTAINER_CONFIGDIR"

# training pack: SkyRL treats each task directory as one prompt. Same filter as the rollout job (old tmux bases cannot start Terminus-2).
"$PY" - "$SRC" "$TASK_LIST" "$OUT/pack" "$N_TASKS" "$SEED" <<'PYEOF'
import json, os, random, sys
src, lst, pack, n, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
ids = [json.loads(l)["task_id"] for l in open(lst) if l.strip()]
skip = set(filter(None, os.environ.get("EXCLUDE_BASE", "ubuntu:20.04,ubuntu:18.04,debian:bullseye,debian:buster").split(",")))
def base(t):
    try:
        return next((l.split()[1] for l in open(os.path.join(src, "tasks", t, "environment", "Dockerfile")) if l.startswith("FROM ")), "")
    except OSError:
        return ""
ids = [t for t in ids if base(t) not in skip]
random.Random(seed).shuffle(ids)
ids = ids[:n] if n > 0 else ids
for t in ids:
    os.symlink(os.path.join(src, "tasks", t), os.path.join(pack, t))
print(f"pack: {len(ids)} tasks")
PYEOF
PROMPT_COUNT=$(ls "$OUT/pack" | wc -l)
[[ "$PROMPT_COUNT" -gt 0 ]] || { echo "empty pack" >&2; exit 1; }
# SkyRL drops the tail of each batch to a multiple of the policy data-parallel size; a batch smaller than POLICY_GPUS becomes empty
# ("Generating Trajectories: 0it" then "No outputs generated").
(( PROMPT_COUNT % POLICY_GPUS == 0 )) || { echo "prompts per step ($PROMPT_COUNT) must be a multiple of POLICY_GPUS ($POLICY_GPUS)" >&2; exit 1; }

server_pid=""; worker_pid=""; sampler_pid=""
cleanup() { trap - EXIT INT TERM
            for p in "$sampler_pid" "$worker_pid" "$server_pid"; do [[ -n "$p" ]] && kill "$p" 2>/dev/null || true; done
            cp -a "$RAY_TMPDIR"/. "$OUT/ray"/ 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# 1. Harbor apptainer bridge (server + worker) for the sandboxes (host side, offline).
APPT="$HARBOR_LAION_ROOT/src/harbor/environments/apptainer"
PYTHON_BIN="$PY" PYTHONPATH="$HARBOR_LAION_ROOT/src" "$APPT/start_server.sh" >"$OUT/service-logs/server.log" 2>&1 & server_pid=$!
for _ in $(seq 1 30); do
  curl -fsS -H "Authorization: Bearer $BRIDGE_AUTH_TOKEN" "$BRIDGE_URL/status" >/dev/null 2>&1 && break; sleep 1
done
curl -fsS -H "Authorization: Bearer $BRIDGE_AUTH_TOKEN" "$BRIDGE_URL/status" >/dev/null \
  || { echo "bridge did not start; see $OUT/service-logs/server.log" >&2; exit 1; }
PYTHON_BIN="$PY" PYTHONPATH="$HARBOR_LAION_ROOT/src" "$APPT/start_worker.sh" >"$OUT/service-logs/worker.log" 2>&1 & worker_pid=$!

( while true; do
    { echo "== $(date +%T) instances=$(ls -d "$STAGING_BASE"/*/ 2>/dev/null | wc -l)"; df -h "$STAGING_ROOT" | tail -n 1
      du -sk "$STAGING_BASE"/*/* 2>/dev/null | awk '{n=$2; sub(".*/","",n); s[n]+=$1} END{for(k in s) printf "%8d MB  %s\n", s[k]/1024, k}' | sort -rn | head -n 6
    } >> "$OUT/service-logs/staging-usage.log"
    sleep 60
  done ) & sampler_pid=$!

# 2. SkyRL trainer, inside the CUDA container (driver libraries via --nv); Python and packages come from the venv.
export RAY_TMPDIR="/tmp/raytmp-$RUN_ID"; mkdir -p "$RAY_TMPDIR"
export PYTHONPATH="$SKYRL_ROOT:$HARBOR_LAION_ROOT/src:$CONTROL_ROOT/src"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 RAY_DEDUP_LOGS=0 VLLM_WORKER_MULTIPROC_METHOD=fork VLLM_LOGGING_LEVEL=DEBUG
export HOSTED_VLLM_API_KEY=local OPENAI_API_KEY=local LITELLM_LOCAL_MODEL_COST_MAP=True LITELLM_LOG=ERROR
# Harbor-specific sampling patches from src/sitecustomize.py (lossless token path through a single vLLM engine).
export OELLM_PATCH_HARBOR_VLLM_TOKENS=1 OELLM_HARBOR_DIRECT_SINGLE_ENGINE=1 OELLM_PATCH_MATH_EQUIV_THREADS=1
export HF_HOME="$ROOT/hf-cache" XDG_CACHE_HOME="$OUT/xdg" TRITON_CACHE_DIR="${TMPDIR:-/tmp}/triton-$RUN_ID"
export BRIDGE_URL BRIDGE_AUTH_TOKEN SIF_CACHE
echo "pack=$PROMPT_COUNT tasks, $N_SAMPLES_PER_PROMPT samples each, $TRAIN_STEPS steps, policy GPUs=$POLICY_GPUS + 1 engine; out=$OUT"

cd "$SKYRL_ROOT"
singularity exec --nv -B /leonardo_work,/leonardo_scratch,/dev/shm "$CONTAINER" "$TPY" "$CONTROL_ROOT/scripts/run_harbor_train.py" \
  data.train_data="['$OUT/pack']" data.val_data="[]" \
  harbor_trial_config.trials_dir="$OUT/jobs" \
  harbor_trial_config.agent.name=terminus-2 \
  harbor_trial_config.agent.override_timeout_sec="$AGENT_TIMEOUT_SEC" \
  harbor_trial_config.agent.kwargs.max_turns="$MAX_TURNS" \
  harbor_trial_config.agent.kwargs.suppress_max_turns_warning=true \
  harbor_trial_config.agent.kwargs.enable_summarize=false \
  harbor_trial_config.agent.kwargs.collect_rollout_details=true \
  harbor_trial_config.agent.kwargs.record_terminal_session=false \
  harbor_trial_config.agent.kwargs.temperature="$TEMPERATURE" \
  harbor_trial_config.agent.kwargs.model_info.max_input_tokens="$MAX_MODEL_LEN" \
  harbor_trial_config.agent.kwargs.model_info.max_output_tokens="$MAX_TOKENS_PER_TURN" \
  harbor_trial_config.agent.kwargs.model_info.input_cost_per_token=0.0 \
  harbor_trial_config.agent.kwargs.model_info.output_cost_per_token=0.0 \
  harbor_trial_config.agent.kwargs.llm_kwargs.max_tokens="$MAX_TOKENS_PER_TURN" \
  harbor_trial_config.agent.kwargs.llm_kwargs.timeout=300 \
  harbor_trial_config.agent.kwargs.llm_kwargs.max_retries=0 \
  harbor_trial_config.environment.type=apptainer \
  harbor_trial_config.environment.kwargs.bridge_url="$BRIDGE_URL" \
  harbor_trial_config.environment.kwargs.sif_cache="$SIF_CACHE" \
  trainer.policy.model.path="$MODEL" trainer.strategy=fsdp2 \
  trainer.placement.colocate_all=false \
  trainer.placement.policy_num_nodes=1 trainer.placement.policy_num_gpus_per_node="$POLICY_GPUS" \
  generator.inference_engine.served_model_name=policy \
  generator.inference_engine.num_engines=1 generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.backend=vllm generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.inference_engine.gpu_memory_utilization=0.85 generator.inference_engine.max_num_seqs=16 \
  generator.inference_engine.engine_init_kwargs.max_model_len="$MAX_MODEL_LEN" \
  generator.step_wise_trajectories=true generator.merge_stepwise_output=true \
  generator.use_cache_salt=true generator.batched=false \
  generator.n_samples_per_prompt="$N_SAMPLES_PER_PROMPT" \
  generator.sampling_params.max_generate_length="$MAX_TOKENS_PER_TURN" \
  generator.rate_limit.enabled=true generator.rate_limit.trajectories_per_second=2 generator.rate_limit.max_concurrency=16 \
  trainer.algorithm.max_seq_len="$MAX_MODEL_LEN" trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.use_kl_loss=false trainer.algorithm.use_kl_in_reward=false \
  trainer.max_training_steps="$TRAIN_STEPS" trainer.epochs="$TRAIN_STEPS" \
  trainer.train_batch_size="$PROMPT_COUNT" trainer.policy_mini_batch_size="$PROMPT_COUNT" \
  trainer.micro_forward_batch_size_per_gpu=1 trainer.micro_train_batch_size_per_gpu=1 \
  trainer.max_prompt_length=4096 trainer.remove_microbatch_padding=false trainer.flash_attn=false \
  trainer.policy.optimizer_config.lr="$LR" trainer.eval_before_train=false trainer.eval_interval=-1 \
  trainer.ckpt_interval="$TRAIN_STEPS" trainer.hf_save_interval="$TRAIN_STEPS" trainer.max_ckpts_to_keep=1 \
  trainer.logger=console trainer.project_name=oellm-laion-harbor trainer.run_name="leonardo-$RUN_ID" trainer.resume_mode=null \
  trainer.ckpt_path="$OUT/checkpoints" trainer.export_path="$OUT/exports" trainer.log_path="$OUT/logs" \
  2>&1 | tee "$OUT/logs/training.log"

echo "laion_skyrl_train_artifact=$OUT"
