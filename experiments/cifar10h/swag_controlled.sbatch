#!/bin/bash
#SBATCH --job-name=swag_ctl
#SBATCH --mem=64G
#SBATCH --output=logs/swag_%A-%a.log
#SBATCH --error=logs/swag_%A-%a.log
##SBATCH --partition=gpufast  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --array=0-2
#
# SWAG on the W&B base checkpoints of the probly CIFAR-10 benchmark (swag_controlled.py).
#   task -> seed: SLURM_ARRAY_TASK_ID + 1  (W&B seeds are 1-3)
#
# Stage 1 (benchmark env): checkpoint reload, continued SGD at the constant lr 0.05 (40 epochs), rank-20 SWAG
#   collection, and the predictions.npz of the three run dirs (swag S=30, swag_swa S=1, sgd_ctl S=1).
# Stage 2 (fork-of-record env, uv venv per task as in extended.sbatch): the gate on the reference run
#   (mc_dropout, seed 1), then compute_decomposition and compute_metrics (cross_entropy, zero_one) and the Brier
#   metrics of the three run dirs.
#
# Time per task on a V100: about 50-70 min (40 epochs of about 40 s, 31 BatchNorm passes of about 12 s, 32 test
# passes of about 3 s, SWAG sampling on the CPU, stage 2); the 4 h limit leaves a margin.
#
# Optional environment overrides: EPOCHS=<n>, SAMPLES=<n>; SMOKE=1 is a short test configuration (2 epochs, S=3,
#   run-dir suffix __smoke).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
REB=$EUEVAL_WORKDIR

SEED=$(( SLURM_ARRAY_TASK_ID + 1 ))
if [[ "${SMOKE:-}" == "1" ]]; then SMOKE_FLAG="--smoke"; SMOKE_SUFFIX="__smoke"; else SMOKE_FLAG=""; SMOKE_SUFFIX=""; fi
EPOCHS_ARG="${EPOCHS:+--epochs $EPOCHS}"
SAMPLES_ARG="${SAMPLES:+--samples $SAMPLES}"

echo "=== swag_controlled seed=${SEED} smoke='${SMOKE_FLAG}' ==="

# ---- Stage 1: benchmark-native continuation and extraction ---------------
PYTHONPATH=$EUEVAL_PROBLY_BENCH/src \
    $EUEVAL_PROBLY_BENCH/.venv/bin/python "$REB/bridge/swag_controlled.py" \
    --phase train --seed "$SEED" $SMOKE_FLAG $EPOCHS_ARG $SAMPLES_ARG

# ---- Stage 2: decomposition and metrics of the fork-of-record (the gate stops on a mismatch)
cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}-swag"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active

python "$REB/bridge/swag_controlled.py" \
    --phase metrics --seed "$SEED" $SMOKE_FLAG $EPOCHS_ARG $SAMPLES_ARG

for LABEL in swag swag_swa sgd_ctl; do
    for LOSS in cross_entropy zero_one brier; do
        F="$REB/runs/20260728_wandb_${LABEL}_cifar10h_seed${SEED}${SMOKE_SUFFIX}/metrics_${LOSS}.json"
        echo "----- $F -----"
        cat "$F" || true
        echo
    done
done
echo "SWAG CONTROLLED seed${SEED} COMPLETE"
