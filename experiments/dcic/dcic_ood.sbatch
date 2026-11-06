#!/bin/bash
#SBATCH --job-name=dcic_ood
#SBATCH --mem=48G
#SBATCH --output=logs/dcic_ood_%A-%a.log
#SBATCH --error=logs/dcic_ood_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition (experiments/README.md)
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=20:00:00
##SBATCH --nice=2000  # pass --nice to sbatch to lower the priority of these jobs
#
# Far-OOD detection of the archived DCIC runs (dcic_ood.py). One array task per training dataset
# (DATASETS, space-separated; array index = position), in a per-job uv venv of the epistemic-eval fork.
# Environment: DATASETS, EXTRA (further dcic_ood.py flags, e.g. --aggregate).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR
IFS=' ' read -r -a DS_ARR <<< "${DATASETS:-benthic dcic_synthetic mice_bone pig plankton quality_mri treeversity_1 treeversity_6 turkey}"
DS="${DS_ARR[${SLURM_ARRAY_TASK_ID:-0}]}"
EXTRA="${EXTRA:-}"
echo "=== dcic_ood dataset=${DS} extra=${EXTRA} host=$(hostname) ==="

cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active
python "$REB/bridge/dcic_ood.py" --dataset "${DS}" ${EXTRA}
echo "DCIC OOD TASK ${DS} DONE"
