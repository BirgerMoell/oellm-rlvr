#!/usr/bin/env bash
# Primary Slurm task wrapper when reward-model servers share the last Ray node (reward_model.nodes == 0).
# Both Ray (in the TMAX container) and the reward servers (in RM_CONTAINER) run inside the same primary
# `srun --gpus-per-task=mi250:8` step so Slurm exposes all 8 GCDs cleanly without `--overlap` cgroup gaps.
# - Nodes 0..(RAY_NNODES-2): run Ray on all GPUS_PER_NODE GPUs.
# - Node (RAY_NNODES-1): run Ray on GPUs 0..(K-1) and RM_SERVERS reward servers on GPUs K..(GPUS_PER_NODE-1),
#   where K = GPUS_PER_NODE - SHARED_RM_GPUS. Fail fast if either side exits.
set -euo pipefail
: "${CONTROL_ROOT:?}" "${CONTAINER:?}" "${BIND:?}" "${PYTHONPATH:?}" "${RAY_TMPDIR:?}" "${RAY_BIN:?}"
: "${HEAD_IP:?}" "${RAY_PORT:?}" "${GPUS_PER_NODE:?}" "${RAY_NNODES:?}"
: "${SHARED_RM_GPUS:?}" "${RM_SERVERS:?}" "${RM:?}" "${RM_CONTAINER:?}" "${REGISTRY:?}" "${TOKEN_FILE:?}" "${LOG_DIR:?}"
: "${TP:?}" "${RM_PORT:?}" "${RM_STAGE:?}"

ACCEL_ARGS=()
if [[ -n "${ACCELERATOR_FLAG:-}" ]]; then ACCEL_ARGS=("$ACCELERATOR_FLAG"); fi

PROCID="${SLURM_PROCID:-0}"
SHARED_PROCID=$(( RAY_NNODES - 1 ))

if [[ "$PROCID" -ne "$SHARED_PROCID" ]]; then
  if [[ "${ACCELERATOR:-rocm}" == "cuda" ]]; then
    exec env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES \
      singularity exec "${ACCEL_ARGS[@]}" -B "$BIND" "$CONTAINER" \
      env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES PYTHONPATH="$PYTHONPATH" RAY_TMPDIR="$RAY_TMPDIR" RAY_BIN="$RAY_BIN" \
      bash "$CONTROL_ROOT/scripts/ray_node.sh" "$HEAD_IP" "$RAY_PORT" "$GPUS_PER_NODE"
  else
    exec env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES \
      singularity exec "${ACCEL_ARGS[@]}" -B "$BIND" "$CONTAINER" \
      env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES PYTHONPATH="$PYTHONPATH" RAY_TMPDIR="$RAY_TMPDIR" RAY_BIN="$RAY_BIN" \
      bash "$CONTROL_ROOT/scripts/ray_node.sh" "$HEAD_IP" "$RAY_PORT" "$GPUS_PER_NODE"
  fi
fi

RAY_GPUS=$(( GPUS_PER_NODE - SHARED_RM_GPUS ))
RAY_DEVS="$(seq -s, 0 $(( RAY_GPUS - 1 )))"
node="$(hostname -s)"

RM_PID=""
RAY_PID=""
cleanup() {
  if [[ -n "$RM_PID" ]]; then kill "$RM_PID" 2>/dev/null || true; fi
  if [[ -n "$RAY_PID" ]]; then kill "$RAY_PID" 2>/dev/null || true; fi
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "$node: shared node: Ray on GPUs $RAY_DEVS ($RAY_GPUS GPUs), $RM_SERVERS RM servers on GPUs ${RAY_GPUS}..$(( GPUS_PER_NODE - 1 )) (TP=$TP)"

CONTROL_ROOT="$CONTROL_ROOT" RM="$RM" RM_CONTAINER="$RM_CONTAINER" \
  REGISTRY="$REGISTRY" TOKEN_FILE="$TOKEN_FILE" LOG_DIR="$LOG_DIR" BIND="$BIND" \
  TP="$TP" GPUS="$SHARED_RM_GPUS" GPU_OFFSET="$RAY_GPUS" SERVERS="$RM_SERVERS" PORT="$RM_PORT" RM_STAGE="$RM_STAGE" \
  bash "$CONTROL_ROOT/scripts/reward_model_node.sh" &
RM_PID=$!

# On ROCm, pass ONLY HIP_VISIBLE_DEVICES (never CUDA_VISIBLE_DEVICES) to Ray:
# Ray's AMDGPUAcceleratorManager sets HIP_VISIBLE_DEVICES per worker and raises
# ValueError if an inherited CUDA_VISIBLE_DEVICES disagrees with it.
if [[ "${ACCELERATOR:-rocm}" == "cuda" ]]; then
  env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES="$RAY_DEVS" \
    singularity exec "${ACCEL_ARGS[@]}" -B "$BIND" "$CONTAINER" \
    env -u ROCR_VISIBLE_DEVICES -u HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES="$RAY_DEVS" \
    PYTHONPATH="$PYTHONPATH" RAY_TMPDIR="$RAY_TMPDIR" RAY_BIN="$RAY_BIN" \
    bash "$CONTROL_ROOT/scripts/ray_node.sh" "$HEAD_IP" "$RAY_PORT" "$RAY_GPUS" &
else
  env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$RAY_DEVS" \
    singularity exec "${ACCEL_ARGS[@]}" -B "$BIND" "$CONTAINER" \
    env -u ROCR_VISIBLE_DEVICES -u CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES="$RAY_DEVS" \
    PYTHONPATH="$PYTHONPATH" RAY_TMPDIR="$RAY_TMPDIR" RAY_BIN="$RAY_BIN" \
    bash "$CONTROL_ROOT/scripts/ray_node.sh" "$HEAD_IP" "$RAY_PORT" "$RAY_GPUS" &
fi
RAY_PID=$!

while :; do
  if ! kill -0 "$RM_PID" 2>/dev/null; then
    status=0
    wait "$RM_PID" || status=$?
    echo "$node: shared-node reward servers exited (status $status); stopping Ray on $node" >&2
    exit 1
  fi
  if ! kill -0 "$RAY_PID" 2>/dev/null; then
    status=0
    wait "$RAY_PID" || status=$?
    echo "$node: shared-node Ray exited (status $status); stopping reward servers on $node" >&2
    exit "$status"
  fi
  sleep 5
done
