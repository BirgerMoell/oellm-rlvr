#!/usr/bin/env bash
# Qualify the learned reward model's servers on one LUMI node before an RLAIF run: start 8/TP servers
# (scripts/reward_model_node.sh) and score a check table against the RM training run's own rewards
# (scripts/check_reward_model.py). Submit from the oellm-rlvr root after `source lumi.env` (account):
#   RM=/path/served-rm ITEMS=/path/check_items.parquet [TP=2] sbatch scripts/lumi_reward_model_check.sbatch
#SBATCH --job-name=rm-server-check
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=mi250:8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%j.%x.out
#SBATCH --error=logs/%j.%x.err

set -euo pipefail
: "${RM:?set RM to the served RM directory}" "${ITEMS:?set ITEMS to the check table}"
export CONTROL_ROOT="$SLURM_SUBMIT_DIR" RM TP=${TP:-2} GPUS=8 PORT=${PORT:-8100}
export RM_CONTAINER=${RM_CONTAINER:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif}
export BIND=/pfs,/scratch,/flash,/project,/projappl,/appl,/var/spool/slurmd,/boot
RUN="$CONTROL_ROOT/outputs/reward-model-check-$SLURM_JOB_ID"
export REGISTRY="$RUN/registry" LOG_DIR="$RUN/logs" TOKEN_FILE="$RUN/secrets/rm_token"
mkdir -p "$REGISTRY" "$LOG_DIR" "$RUN/secrets" && chmod 700 "$RUN/secrets"
(umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > "$TOKEN_FILE")

srun --gpus-per-task=mi250:8 --ntasks=1 bash "$CONTROL_ROOT/scripts/reward_model_node.sh" &
SERVERS=$!
srun --overlap --ntasks=1 --gpu-bind=none singularity exec -B "$BIND" "$RM_CONTAINER" python -I -u \
    "$CONTROL_ROOT/scripts/check_reward_model.py" --registry "$REGISTRY" --token-file "$TOKEN_FILE" \
    --items "$ITEMS" --servers $(( GPUS / TP )) --wait 1500 --out "$RUN/check.json" &
CHECK=$!
trap 'kill $SERVERS $CHECK 2>/dev/null || true' EXIT
while kill -0 "$CHECK" 2>/dev/null; do          # stop waiting for servers that have died
    if ! kill -0 "$SERVERS" 2>/dev/null; then echo "the reward servers exited; see $LOG_DIR" >&2; exit 1; fi
    sleep 10
done
wait "$CHECK"
