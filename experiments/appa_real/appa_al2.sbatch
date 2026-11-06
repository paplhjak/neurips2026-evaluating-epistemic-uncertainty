#!/bin/bash
#SBATCH --job-name=appaal2
##SBATCH --partition=cpu  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=logs/appaal2_%A-%a.log
# APPA-REAL active learning with every method (bridge/appa_al2.py); CPU only. Array over TASKFILE lines "<label> <seed>".
# Upstream probly 9b35ae48 for every method, the fork checkout ($EUEVAL_PROBLY_FORK) for SubEnsemble with MLP heads;
# the decomposition server runs in the fork-of-record env (appa/venv). EXTRA: further arguments of appa_al2.py, e.g.
# "--train-labels one --arms random E regret --out <dir>" for the one-label protocol.
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 WANDB_MODE=disabled
export WANDB_DIR=$EUEVAL_SCRATCH/neurips2026_scratch/wandb
REB=$EUEVAL_WORKDIR
V=$EUEVAL_PROBLY_UPSTREAM
FK=$EUEVAL_PROBLY_FORK
TASKFILE="${TASKFILE:?set TASKFILE}"
read -r LABEL SEED <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")"
[[ -n "${SEED:-}" ]] || { echo "bad task line $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
[[ "$(git -C "$V" rev-parse HEAD)" == 9b35ae488160979a0a3264fa82354ad7379b1f74 ]] || { echo "vendor clone moved" >&2; exit 1; }
[[ "$(git -C "$FK" rev-parse --short=8 HEAD)" == 55007c6c ]] || { echo "fork clone moved" >&2; exit 1; }
SRC="$V/src"; APPA_FORK=0
[[ "$LABEL" == subensemble ]] && { SRC="$FK/src"; APPA_FORK=1; }
mkdir -p "$WANDB_DIR"
echo "=== appa_al2 $LABEL $SEED fork=$APPA_FORK host=$(hostname) $(date -Is) ==="
APPA_FORK=$APPA_FORK PYTHONPATH="$SRC" "$V/.venv/bin/python" "$REB/bridge/appa_al2.py" --label "$LABEL" --seed "$SEED" ${EXTRA:-}
echo "APPA_AL2 $LABEL $SEED COMPLETE"
