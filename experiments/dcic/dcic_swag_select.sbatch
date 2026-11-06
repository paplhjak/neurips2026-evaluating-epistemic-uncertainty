#!/bin/bash
#SBATCH --job-name=swagsel
#SBATCH --mem=64G
#SBATCH --output=logs/swagsel_%A-%a.log
#SBATCH --error=logs/swagsel_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition (experiments/README.md)
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=3:00:00
# SWAG learning rate and collection window for DCIC, chosen on validation data (dcic_swag_select.py), on
# upstream probly 9b35ae48. Task line from TASKFILE (tasks/dcic_swag_select.txt): "dataset seed lr [majority|soft]".
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export OMP_NUM_THREADS=4
REB=$EUEVAL_WORKDIR
UP=$EUEVAL_PROBLY_UPSTREAM
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKFILE:?set TASKFILE}")
read -r DS SEED LR TL <<< "$LINE"
echo "=== swag select dataset=$DS seed=$SEED lr=$LR labels=${TL:-majority} host=$(hostname) ==="
PYTHONPATH=$UP/src "$UP/.venv/bin/python" "$REB/bridge/dcic_swag_select.py" --dataset "$DS" --seed "$SEED" \
    --lr "$LR" --train-labels "${TL:-majority}" --num-workers 8
