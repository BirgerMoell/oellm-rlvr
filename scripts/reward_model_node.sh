#!/usr/bin/env bash
# Start the reward servers of one node (one srun task per reward-model node; used by the rendered RLAIF job and
# scripts/lumi_reward_model_check.sbatch). Copies the served RM directory to node-local memory once, then starts
# one scripts/reward_model_server.py per group of TP GPUs; each registers in REGISTRY when ready. Stays in the
# foreground until the step is killed or a server exits (then it stops the others and fails).
# Environment: CONTROL_ROOT, RM (served RM directory), RM_CONTAINER (vLLM >= 0.26), REGISTRY, TOKEN_FILE,
#   LOG_DIR, BIND, and optionally TP (2), GPUS (8), GPU_OFFSET (0), SERVERS (GPUS/TP), PORT (8100, the first
#   server's port), RM_STAGE (1).
set -euo pipefail
: "${CONTROL_ROOT:?}" "${RM:?}" "${RM_CONTAINER:?}" "${REGISTRY:?}" "${TOKEN_FILE:?}" "${LOG_DIR:?}" "${BIND:?}"
TP=${TP:-2}
GPUS=${GPUS:-8}
GPU_OFFSET=${GPU_OFFSET:-0}
SERVERS=${SERVERS:-$(( GPUS / TP ))}
PORT=${PORT:-8100}
node=$(hostname -s)
work=/tmp/oellm-rm-${SLURM_JOB_ID:-local}
mkdir -p "$work/cache" "$REGISTRY" "$LOG_DIR"
trap 'kill $(jobs -p) 2>/dev/null || true; wait || true; rm -rf "$work"' EXIT
rm_dir=$RM
if [[ "${RM_STAGE:-1}" == 1 ]]; then
    # LUMI compute nodes keep only a few GB of file cache, and vLLM's loader reads a checkpoint from Lustre at
    # well under 1 GB/s; a copy to the RAM disk (/tmp) with one stream per file takes seconds. The copies run in
    # a subshell, so they never share this shell's job table with the servers. With them in it, bash 4.4's
    # `wait -n` returned at once while every server was still loading (job 24015133). Each copy's status is
    # checked.
    rm_dir=$work/$(basename "$RM")
    mkdir -p "$rm_dir"
    t0=$(date +%s)
    (
        pids=()
        for f in "$RM"/*; do
            [[ -f "$f" ]] || continue
            cp -L "$f" "$rm_dir/" &
            pids+=($!)
        done
        failed=0
        for p in "${pids[@]}"; do wait "$p" || failed=1; done
        exit "$failed"
    ) || { echo "$node: copying $RM to $rm_dir failed" >&2; exit 1; }
    echo "$node: RM copied to $rm_dir in $(( $(date +%s) - t0 ))s"
fi
servers=()
for i in $(seq 0 $(( SERVERS - 1 ))); do
    devices=$(seq -s, $(( GPU_OFFSET + i * TP )) $(( GPU_OFFSET + i * TP + TP - 1 )))
    HIP_VISIBLE_DEVICES=$devices CUDA_VISIBLE_DEVICES=$devices singularity exec -B "$BIND" "$RM_CONTAINER" env \
        -u ROCR_VISIBLE_DEVICES -u NCCL_DEBUG -u NCCL_DEBUG_SUBSYS \
        -u SSL_CERT_FILE -u REQUESTS_CA_BUNDLE -u CURL_CA_BUNDLE -u NODE_EXTRA_CA_CERTS \
        PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false \
        VLLM_WORKER_MULTIPROC_METHOD=spawn HWLOC_COMPONENTS=-rsmi \
        XDG_CACHE_HOME="$work/cache/xdg" VLLM_CACHE_ROOT="$work/cache/vllm" TRITON_CACHE_DIR="$work/cache/triton" \
        TORCHINDUCTOR_CACHE_DIR="$work/cache/inductor" MIOPEN_USER_DB_PATH="$work/cache/miopen" \
        MIOPEN_CUSTOM_CACHE_DIR="$work/cache/miopen" TMPDIR="$work" \
        python -I -u "$CONTROL_ROOT/scripts/reward_model_server.py" --rm "$rm_dir" --tp "$TP" \
        --port $(( PORT + i )) --registry "$REGISTRY" --token-file "$TOKEN_FILE" \
        > "$LOG_DIR/reward-server.$node.$i.log" 2>&1 &
    servers+=($!)
done
# Fail fast: when one server exits, stop the others and end the step (the training job's watchdog then stops
# the run; a crashed server would otherwise stay in the registry and cost every request routed to it a retry).
# The servers are watched by process id, not with `wait -n` (see above).
while :; do
    for i in "${!servers[@]}"; do
        if ! kill -0 "${servers[$i]}" 2>/dev/null; then
            status=0
            wait "${servers[$i]}" || status=$?
            echo "$node: reward server $i exited (status $status, log $LOG_DIR/reward-server.$node.$i.log);" \
                "stopping this node's servers" >&2
            exit 1
        fi
    done
    sleep 5
done
