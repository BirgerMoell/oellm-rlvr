# Harbor + SkyRL training loop on Leonardo

Status: **smoke-tested end to end** (2 GRPO steps, Qwen3-1.7B, one node). Not yet run with a 9B model or on a pool of tasks with mixed outcomes, so no learning signal has been demonstrated yet. Megatron is not attempted; this is the SkyRL FSDP backend.

## What it is

The same loop as `scripts/lumi_harbor_agentic_train.sbatch` (LUMI), ported to Leonardo's constraints:

```
            one Leonardo node, 4 x A100-64GB
 GPU 0-2   SkyRL policy learner (FSDP2)  <-- GRPO advantages <-- Harbor verifier reward
    |  NCCL weight sync after each step                                  ^
    v                                                                    |
 GPU 3     vLLM engine (1 engine) <-- Terminus-2 agent turns --> apptainer sandbox (bridge server + workers)
```

- **Policy / trainer:** SkyRL (pinned commit `f5bc3b78`), FSDP backend, non-colocated (`colocate_all=false`), step-wise trajectories, GRPO.
- **Rollouts:** Harbor `HarborGenerator` driving Terminus-2 in rootless apptainer sandboxes. The apptainer bridge server and worker run inside the training job; the sandbox images are built and cached by the earlier rollout jobs (see `LEONARDO_LAION_RUNBOOK.md`).
- **Reward:** the task's own Harbor verifier.
- **One vLLM engine only.** The lossless token path (`OELLM_HARBOR_DIRECT_SINGLE_ENGINE=1`, patched in `src/sitecustomize.py`) requires `NUM_ENGINES=1`, so 3 GPUs train and 1 samples.

## Files

| File | Purpose |
| --- | --- |
| `scripts/leonardo_skyrl_bootstrap.sh` | Builds the venv `$RLVR_ROOT/venvs/skyrl-harbor`: SkyRL + vLLM 0.23.0 + torch 2.11 (cu128) + Harbor fork + this repo |
| `scripts/leonardo_skyrl_bootstrap.sbatch` | Runs the bootstrap on `lrd_all_serial` (internet, 4 h). Login nodes kill the install |
| `scripts/leonardo_laion_skyrl_train.sbatch` | The training job (1 node, 4 GPUs) |
| `scripts/leonardo_skyrl_vllm_probe.sbatch` | 1-GPU standalone vLLM load test in the venv, to separate vLLM problems from Ray/SkyRL problems |
| `scripts/run_harbor_train.py` | Entry point (shared with LUMI); prints `OELLM_HARBOR_POLICY_VERSION` so weight sync is visible in logs |

## How to run

```bash
source leonardo.env
sbatch scripts/leonardo_skyrl_bootstrap.sbatch          # once, ~1 h

MODEL=$OELLM_SCRATCH/oellm-rl/models/qwen3-1.7b \
N_TASKS=3 N_SAMPLES_PER_PROMPT=4 TRAIN_STEPS=2 \
sbatch scripts/leonardo_laion_skyrl_train.sbatch
```

Useful knobs (defaults in the sbatch header): `TASK_LIST` (jsonl of `{"task_id": ...}`; give it mixed-outcome tasks for real training), `POLICY_GPUS` (3), `MAX_TURNS` (16), `MAX_MODEL_LEN` (16384), `MAX_TOKENS_PER_TURN` (2048), `LR` (1e-6), `AGENT_TIMEOUT_SEC` (900), `STAGING_ROOT` (`/dev/shm`).

**Batch rule:** SkyRL trims each batch to a multiple of the policy GPU count. If `N_TASKS x N_SAMPLES_PER_PROMPT` is not a multiple of `POLICY_GPUS`, trajectories get dropped, and with too few the step fails with "No outputs generated". The job refuses to start in that case.

Output goes to `$ROOT/laion-train/<dataset>-<jobid>/` (`jobs/`, `logs/training.log`, `checkpoints/`, `exports/`, `service-logs/`).

## Result of the smoke run

Job 64841156, Qwen3-1.7B, 3 tasks x 4 samples, 2 GRPO steps:

- 27 trials scored, 0 errors.
- Policy weight version went 1 to 2: the second step sampled from updated weights.
- Checkpoints and a 16 GB HF export were written.
- All rewards were 0, as expected for a model that size on these tasks. This validates the plumbing, not learning.
- The job hit the 30 min debug-QoS limit during teardown, after step 2 had finished. Use a normal partition (the script's default is `boost_usr_prod`, 2 h) for real runs.

## Problems hit and how they were solved

| Symptom | Cause | Fix |
| --- | --- | --- |
| Resolver cannot find `vllm-router` | Only a `manylinux_2_35` wheel is pinned; Leonardo glibc is 2.28 | Dropped from the compile, installed from PyPI (`0.1.14`) |
| `flash_attn` / `vllm_router` import errors at start | SkyRL imports both unconditionally, even with `flash_attn=false` | Prebuilt flash-attn wheel for torch 2.11 / cp312; router from PyPI |
| `+cu128` / `+cu129` versions unsatisfiable | Wheels not on PyPI | Added the PyTorch cu128, flashinfer and `wheels.vllm.ai/0.23.0/cu129` indexes with `--index-strategy unsafe-best-match` |
| Install silently killed or stalled | Login nodes kill heavy processes | Run on `lrd_all_serial` |
| Missing `litellm`; supabase vs websockets conflict | Harbor installed with `--no-deps`; the SkyRL set pins an incompatible websockets | Install Harbor and this repo with a constraints file (freeze minus websockets) |
| vLLM engine core died silently under Ray | spawn start method hides subprocess logs | `VLLM_WORKER_MULTIPROC_METHOD=fork`, `VLLM_LOGGING_LEVEL=DEBUG`; confirmed vLLM itself with the standalone probe job |
| 0 trajectories, "No outputs generated" | Batch not a multiple of the policy GPU count | `N_TASKS=3` with 4 samples on 3 GPUs, plus the guard in the sbatch |

## Known gaps and next steps

1. **Run with a capable model on mixed-outcome tasks.** Only about 12 mixed tasks are known (a lower bound), so the first real run needs that pool; a 1.7B model gives no signal.
2. **9B memory.** Three A100-64GB with FSDP2 probably need CPU offload / activation checkpointing tuning for a 9B policy plus optimizer. Untested.
3. **Per-step cost.** Checkpoint save takes about 57 s per step; set the save interval deliberately for longer runs.
4. **Sandbox staging.** The "no space left on device" problem in sandbox staging (`/dev/shm`, counted against the job's memory) is not resolved; the staging-usage sampler in the job logs it.
5. **Router version.** `vllm-router` 0.1.14 from PyPI lacks the post1 chat-completions fix; watch for chat-completions oddities.
6. **Megatron backend** is not attempted.
7. **Bootstrap validation.** The manual install steps (flash-attn wheel, router, constrained Harbor install) were folded into `leonardo_skyrl_bootstrap.sh` after the smoke run. The script was syntax-checked but a clean rebuild into a fresh venv has not been run yet.
