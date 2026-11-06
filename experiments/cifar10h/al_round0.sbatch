#!/bin/bash
#SBATCH --job-name=al_round0
#SBATCH --mem=64G
#SBATCH --output=logs/al_round0_%A-%a.log
#SBATCH --error=logs/al_round0_%A-%a.log
##SBATCH --partition=gpu  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00
#SBATCH --array=1-3
#
# Round-0 job of the own-code arms: trains the shared round-0 model per seed (array index = seed, 1-3) before the
# trajectory arrays start, so parallel strategy jobs never race on the shared cache. All active-learning jobs use one
# GPU type (V100), since the GPU model can change active-learning rankings (Ji et al. 2023).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR
cd $EUEVAL_PROBLY_RECORD

VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active

python "$REB/bridge/al_experiment.py" \
    --strategy random --seed "${SLURM_ARRAY_TASK_ID}" \
    --init-size 1000 --acq-size 1000 --rounds 0 --epochs 200 \
    --out-root "$REB/al/prod"
echo "ROUND0 seed=${SLURM_ARRAY_TASK_ID} DONE"
