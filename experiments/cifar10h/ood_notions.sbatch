#!/bin/bash
#SBATCH --job-name=ood_notions
#SBATCH --mem=64G
#SBATCH --output=logs/ood_notions_%A-%a.log
#SBATCH --error=logs/ood_notions_%A-%a.log
##SBATCH --partition=gpu  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=5:00:00
#SBATCH --array=1-3
# OOD AUROC of the CIFAR-10 pool with the epistemic, aleatoric and total scores (ood_notions.py), benchmark env; task =
# seed (1-3). EXTRA: further arguments of ood_notions.py.
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
REB=$EUEVAL_WORKDIR
SEED=${SLURM_ARRAY_TASK_ID}
test -d "$EUEVAL_DATA/MNIST"
PYTHONPATH=$EUEVAL_PROBLY_BENCH/src:$REB/bridge $EUEVAL_PROBLY_BENCH/.venv/bin/python \
    "$REB/bridge/ood_notions.py" --seed "$SEED" ${EXTRA:-}
echo "OOD NOTIONS seed${SEED} DONE"
