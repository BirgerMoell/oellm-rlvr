# LUMI runbook

## 1. Stage immutable inputs

Use shared project or scratch storage for the control repository, the pinned TMAX checkout, model snapshots, datasets, task images, outputs, Hugging Face cache, and the Python venv. Record each Git commit and dataset/model revision. Compute nodes are offline, so a missing artifact will fail after allocation.

The default image is:

```text
/appl/local/laifs/containers/lumi-multitorch-u24r70f21m50t210-20261123_101228/
  lumi-multitorch-full-u24r70f21m50t210-20261123_101228.sif
```

It is LAIFS's patched rebuild of the 2026-08-07 image that Phase A and B qualified, which LAIFS lists as replaced
after the emSign CA incident. Only ca-certificates, certifi, pip and boto3 changed. PyTorch 2.10 (ROCm 7), the gfx90a
vLLM 0.22.1 build with native weight transfer, DeepSpeed 0.19.2 with a prebuilt `cpu_adam` op, Transformers
5.10.1 and mcp 2.0.0 are the same builds, so every Phase-A patch applies unchanged. Configs of earlier runs still
name the 2026-08-07 path. The 2026-10-28 image (vLLM 0.26) needs ports first: the weight-update patch and the
hierarchical receiver use vLLM 0.22 internals. It does run the reward-model servers of RLAIF jobs, in their own
step ([RLAIF](rlaif.md)).

Generated jobs put Triton, TorchInductor, CUDA/HIP, MIOpen, XDG, and temporary compiler output under the
job-specific node-local `RAY_TMP` directory. Do not let concurrent vLLM compilation fall back to `$HOME`:
the shared home filesystem is small, and a full home produces misleading EngineCore GPU-init failures in
addition to the direct LLVM `Disk quota exceeded` error.

## 2. Runtime: the image's python and a path-only overlay

TMAX needs a few packages the image lacks. `scripts/build_lumi_runtime.sh` unpacks them, without installing
anything, into `${OELLM_SCRATCH}/oellm-rl/runtime/tmax-overlay` for the image's own python. It also checks out
OLMo-core at TMAX's lock pin, stages NLTK's punkt data and checks out TMAX at the pinned commit. Run it once on a
login node, which has network access; compute nodes are offline:

```bash
source lumi.env                      # template: lumi.env.example
bash scripts/build_lumi_runtime.sh   # then: scripts/check_lumi_runtime.py runs in the image
```

- **Packages.** Ray 2.54.0 (the Phase-A version) and lingua 2.2.0, which `multilingual_math` needs, are compiled
  cp312 wheels. The other 14 are pure Python: cached-path, dataclass-extensions, bettermap, beaker-py, backoff,
  immutabledict, langdetect, litellm 1.75.0, openenv-core 0.3.0, fastmcp-slim, py-key-value-aio, beartype,
  exceptiongroup and antlr4 4.11, whose dist-info sympy's LaTeX parser checks. Every file is checked against its
  sha256.
- **How the set was found.** It is the import closure of `open_instruct.grpo_fast` with every Stage-5 and RLAIF
  patch flag, found empirically in the image.
- **Not needed.** liger-kernel (TMAX's own tiled loss is pure torch), flash-linear-attention (Qwen3.5 only),
  hf-transfer and nvitop.

Configs then use:

```yaml
platform:
  python_path: ["${OELLM_SCRATCH}/oellm-rl/runtime/tmax-overlay", "${OELLM_SCRATCH}/oellm-rl/runtime/olmo-core/src"]
backend:
  python: /opt/venv/bin/python
  ray_bin: scripts/ray_module.sh     # Ray's CLI entry point; there is no `ray` console script without pip
```

`python_path` goes on PYTHONPATH after the control plane's `src` (whose `sitecustomize.py` installs the
`OELLM_PATCH_*` hooks in the driver and every Ray worker) and the TMAX checkout. Do not set PYTHONPATH through
`environment:`, which would replace the whole path. An overlay must never contain a `sitecustomize.py`.

The image defines its own PYTHONPATH (`/opt/venv/lib/python3.12/site-packages`), and inside the container it
takes precedence over the host's. So the rendered job passes the full path explicitly
(`env PYTHONPATH="$PYTHONPATH"`) to every step that runs Ray, the control plane or TMAX; Ray lives only in the
overlay. Without it, job `24015133`'s readiness check could not import Ray. Host-side helpers in the job run
`python3 -I`, because the host's Python 3.6 cannot parse the control plane's `sitecustomize.py`.

**TMAX's dataset cache.** Before it starts any engine, TMAX tokenizes and filters the whole training pool and
caches the result in `<TMAX checkout>/local_dataset_cache/<hash>`. The hash covers the dataset arguments and the
tokenizer config. A job that finds its entry loads it in seconds. The RLAIF pool's 126,859 prompts took 27
minutes on the GPU nodes (job `24015478`), with every GPU idle. Two things keep that off the GPU nodes:
- With `stage_to_local`, the launcher points `--model_name_or_path` at the job's node-local copy, whose path
  changes from job to job. `build_backend_argv` therefore passes `--tokenizer_name_or_path model.local_path`, so
  the hash stays the same across jobs. The copy's tokenizer is the same file.
- `scripts/cache_tmax_dataset.py` builds the entry on a login node from the job's own TMAX command line, with
  `--cache_dataset_only`. It caps the tokenizer processes (`--cpus`, 24 by default) and makes TMAX's local
  `ray.init()` small. At its defaults, Ray would detect 256 CPUs, start a worker for each and exceed the login
  node's limit of 4,096 threads per user, and its object store would not fit the 64 GB per-process limit.
  ```bash
  singularity exec -B /pfs,/scratch,/project,/flash,/run/user/$(id -u) $SIF env PYTHONNOUSERSITE=1 \
      XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR PYTHONPATH=$PWD/src /opt/venv/bin/python scripts/cache_tmax_dataset.py \
      --config configs/lumi-rlaif-prelude-e8-search-rl-mixed-8node.yaml
  ```
  Run it once per pool and tokenizer, and not while a job could write the same entry.

The code-execution server then runs with the image's python and binds only the TMAX sources and the overlay,
read-only. The `wiki_search` server runs in the container when `search_api.python` is unset; bm25s and PyStemmer
must then be on `python_path`. The older `scripts/bootstrap_lumi_env.sh` builds a pip venv instead; it is
kept for the Phase-A configs.

To reproduce the Qwen3.5-2B smokes, stage `hamishivi/Qwen3.5-2B` on shared storage. Keep the canonical repository ID in
`model.name_or_path` and set `model.local_path` to the staged snapshot. The control-plane launcher resolves
TMAX, Transformers, and vLLM to that local directory, so the offline compute job does not need a token or a
complete Hugging Face cache layout.

The LUMI profiles enable guarded, lazy compatibility hooks in every driver and Ray worker.
The hooks run only when the relevant vLLM module is imported, so Ray's generic prestarted workers remain cheap:

- `OELLM_PATCH_VLLM_MAMBA_ENUM=1` normalizes the unused `CUSTOM=None` Mamba backend enum value that
  vLLM's own `msgspec` IPC decoder rejects for Qwen3.5.
- `OELLM_PATCH_VLLM_QWEN35_TEXT=1` registers vLLM's shipped native `Qwen3_5ForCausalLM` class and restores
  its hybrid GDN state-cache interface. The LUMI vLLM 0.22.1 build otherwise falls back to the multimodal
  class or constructs the text model's KV cache without a Mamba block size.
- `OELLM_PATCH_VLLM_WEIGHT_UPDATE=1` wraps TMAX's packed update in the `start_weight_update` /
  `finish_weight_update` transaction newly required by vLLM 0.22.1.
- `OELLM_PATCH_RAY_ROCM_VISIBILITY=1` copies Ray's actor-specific `HIP_VISIBLE_DEVICES` assignment to
  vLLM's `CUDA_VISIBLE_DEVICES` alias immediately before EngineCore starts. Ray 2.54 updates the HIP mask,
  while vLLM 0.22.1 can otherwise retain the all-device alias created at import time; with eight concurrent
  engines this surfaced as `DP adjusted local rank 0 is out of bounds`.
- Math profiles use `OELLM_PATCH_MATH_EQUIV_THREADS=1` because the pinned verifier invokes symbolic LaTeX
  comparison in an executor thread while its timeout tries to install a main-thread-only `SIGALRM` handler.
  The hook skips that signal operation off the main thread and rejects extracted expressions over 512
  characters before symbolic parsing.
- Code profiles use `OELLM_PATCH_SWERL_APPTAINER_KWARGS=1` to register the LUMI `slurm_apptainer`
  backend and filter prepared-backend defaults before pinned TMAX constructs a plain Apptainer backend.

Hierarchical transfer also uses the control launcher's canonical `open_instruct.grpo_fast` entry point. This
is necessary because `runpy(..., run_name="__main__")` defines the trainer only in `__main__` and bypasses the
canonical module's compatibility hook. The launcher reproduces the pinned script footer and restores its
legacy module-global `streaming_config` inside each trainer actor; remove this shim when the pinned backend
uses `self.streaming_config` consistently.

Remove each flag after upgrading TMAX or vLLM to a pair that implements the corresponding behavior natively.

## 3. Qualify in layers

The one-node smoke profiles target LUMI's `dev-g` partition; the four-node production profile targets
`standard-g`. Change the partition only when local allocation policy requires it.

Run these in order:

1. `oellm-rlvr validate` and `topology` locally.
2. `doctor` on LUMI to resolve paths and the pinned Git commit.
3. A one-node preflight allocation that imports torch/Ray/vLLM/Open-Instruct and sees eight GCDs.
4. The bounded math smoke, proving rollout → verifier → learner step → weight broadcast.
5. The code smoke, additionally proving Apptainer reset, bash interaction, deferred tests, and reward parsing.
6. A signal-qualification run with active sampling and nonzero within-group reward variance.
7. A two-node weight-sync run before the four-node production profile.

The committed one-node smoke profiles disable active sampling and zero-standard-deviation filtering so they
finish even when a weak base policy receives identical rewards. The four-node profile enables active sampling.
Do not scale a run that has all-equal rewards, zero gradients, near-total truncation, high verifier errors, or
unbounded policy lag.

The LUMI profiles currently use `sequence_parallel_size: 1`. In the pinned August 2026 container, FLA's
context-parallel `chunk_delta_h` Triton kernel can fail AMD MLIR compilation on variable real-rollout shapes
even though the fixed-shape dummy step passes. Raise sequence parallelism only after a real learner-step smoke
passes in the exact replacement container/FLA/Triton combination.

## 4. Code sandbox image

The trainer container and task container have different roles. The LUMI AI Factory SIF runs PyTorch, Ray,
and vLLM. Nested setuid Apptainer is unavailable inside that SIF, while unprivileged nested execution depends
on user namespaces that may be exhausted or disabled. The `slurm_apptainer` backend therefore launches the
host Singularity runtime in a same-node overlapping Slurm step. It binds only an isolated per-episode
workspace, output, logs, tests, root, and temporary directory into the read-only task image.

Build the smoke task sandbox once on a login node:

```bash
bash scripts/build_lumi_task_sandbox.sh \
  /scratch/project_465002530/users/bmoell/sandboxes/python-3.12-slim
```

The smoke image contains only Python 3.12 and its standard library. Build a task-specific image with the
required runtimes and test dependencies for broader code training; generated code does not need the training
stack.

Each task directory contains:

```text
task-data/<task-id>/
├── instruction.md
├── image.txt
├── environment/seeds/...
└── tests/test.sh
```

The backend copies only seeds to `/workspace` during reset. At submission it uploads `tests/`, executes `/tests/test.sh`, and reads `/logs/verifier/reward.txt`. A test script must always write a reward on success and should leave no partial positive reward on failure.

For repeated task images, use `prepared_apptainer` after the basic `apptainer` smoke succeeds. Prepared mode amortizes setup and image work but has more cache/state invariants; keep its cache on fast shared or node-local storage, never `$HOME`.

## 5. Ray and networking

The generated job starts one Ray node per Slurm node in the single long-lived primary Slurm step. That step
requests all eight GCDs per task explicitly; making it an overlapping step can leave the orchestrator without
the complete device allocation on LUMI. Short readiness and driver steps use `--overlap`, but execute no GPU
work directly: their Ray actors consume the GPU resources advertised by the primary step. Ray keeps its Unix
sockets in short node-local `/tmp` paths. The driver runs once on the Ray head. `NCCL_SOCKET_IFNAME` selects
LUMI's `hsn` interfaces in the cross-node qualification profile.

The LAIF `lumi-multitorch-full` image contains a matched ROCm/ROCr userspace and the Libfabric RCCL network plugin. The generated ROCm launch intentionally does not pass Singularity's `--rocm`: that flag replaces image libraries with host libraries and can produce a node-dependent HSA ABI mismatch. CUDA profiles still use `--nv`.

ROCm launches also set `HWLOC_COMPONENTS=-rsmi`. Ray performs the GPU placement, while the AMD-SMI hwloc
device-discovery component in the current LAIF environment can raise `SIGFPE` when several FSDP workers
initialize concurrently. This excludes only redundant RSMI discovery and keeps CPU/NUMA topology discovery.
The syntax follows hwloc's documented runtime component blacklist:
<https://hwloc.readthedocs.io/en/hwloc-2.14.0/doxygen/html/faq.html>.

Qualify the native transfer communicator before loading a multi-billion-parameter model:

```bash
# Proven cross-node control: trainer rank 0 plus one independently masked engine.
sbatch --export=ALL,PROBE_WORLD_SIZE=2 scripts/lumi_weight_transfer_probe.sbatch

# Intended scale-up: trainer rank 0 plus eight independently masked engines.
sbatch --export=ALL,PROBE_WORLD_SIZE=9 scripts/lumi_weight_transfer_probe.sbatch

# Preferred scale-up: one cross-node pair plus seven local relay pairs.
sbatch scripts/lumi_hierarchical_weight_transfer_probe.sbatch
```

The probes use vLLM's production stateless NCCL/RCCL communicator and broadcast a sentinel GPU tensor. They
emit one JSON record per role/rank and fail after three minutes. On 2026-08-26 the two-rank topology completed
over `NET/Libfabric` in about 5.5 seconds, while the nine-rank topology stalled while building local `P2P/IPC`
links among the eight engine processes. On 2026-09-04 the hierarchical replacement completed as job
`21722061` in 2m03s: trainer→relay crossed the nodes and seven independent relay→leaf links delivered the
sentinel locally. Keep this probe as the fast gate before the full eight-engine profile below.

```bash
oellm-rlvr render-slurm \
  --config configs/lumi-math-oellm9b-256k-sft-hierarchical-2node.yaml \
  --output oellm9b-hierarchical.sbatch
sbatch oellm9b-hierarchical.sbatch
```

The profile occupies all 16 allocated GCDs. Success requires all eight engine initialization messages, the
initial and post-update syncs, two nonzero-gradient updates, 128 complete rollouts, and `COMPLETED 0:0`.

This gate passed on 2026-09-05 as job `21734954`: `COMPLETED 0:0` in 14m52s, eight engines, an 80-second
hierarchical communicator setup, gradient norms `0.38` and `0.39`, zero stale results, and a 3.81-second
post-update sync. All 128 saved rollouts stopped normally; all 16 prompt groups had mixed binary rewards.
See [the qualification record](qualification-2026-08-24.md) for hashes, metrics, and failure isolation.

If Ray fails to join, check name/IP resolution and Slurm step overlap before changing training code. If native weight transfer fails, verify that the LUMI vLLM is still the system build and that pip did not replace torch or vLLM.

## 6. Monitoring and promotion

Track at least:

- mean and per-domain reward;
- fraction of prompt groups with zero reward standard deviation;
- response length and clipped/truncated fraction;
- tool parser, environment reset, sandbox timeout, and test failure counts;
- entropy and KL/divergence metrics;
- rollout policy version, learner version, and maximum lag;
- generation, verification, weight-sync, and learner step throughput.

The defaults reject more than 80% zero-signal groups, 15% truncation, 2% verifier/system errors, or policy lag above four learner versions. Task failures are valid reward-zero outcomes; infrastructure failures are not and must remain separately labeled.

## 7. Recovery

Outputs, trainer checkpoints, traces, and rollout shards must live on shared storage. Ray state is ephemeral. On preemption or node failure, allocate a fresh cluster and resume from the backend checkpoint state; never try to reuse a half-dead Ray cluster. Keep run YAML, rendered sbatch, Git revisions, SIF path/digest, dataset revisions, and logs together under the run directory.

### Node-local checkpoint staging

Set `model.stage_to_local: true` for large local Hugging Face checkpoints, especially single-file 9B exports.
The rendered job copies the immutable checkpoint once to `$JOB_TMPDIR/model` on every allocated node before
Ray starts, verifies that the config and safetensors payload are present, and makes the backend use that
node-local path. Outputs and restart state remain on shared storage. This prevents all learner ranks and rollout
engines from concurrently faulting the same multi-gigabyte Lustre file.

`training.learner_initialization_timeout_seconds` bounds the eight learner `from_pretrained` futures (900
seconds by default). Each actor logs its rank, resolved model path, start time, and completion time. A wedged
startup therefore fails with an explicit learner-initialization error rather than consuming the entire Slurm
walltime. A timeout is a failed startup: allocate a fresh Ray cluster; do not reuse the partially initialized
actors.

When `training.checkpoint_state_freq` is positive, the launcher passes an explicit shared state directory to
TMAX. It defaults to `<output.directory>_state` and can be overridden with
`training.checkpoint_state_directory`. Reusing the same config resumes from the newest valid DeepSpeed state;
use a new output and state path when intentionally starting over.
