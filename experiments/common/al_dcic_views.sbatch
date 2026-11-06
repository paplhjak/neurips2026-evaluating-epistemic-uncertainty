#!/bin/bash
#SBATCH --job-name=aldcicviews
##SBATCH --partition=cpu,cpufast  # cluster-specific: set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=3:50:00
#SBATCH --output=logs/aldcicviews_%A-%a.log
# Views of the models retrained in the DCIC active-learning experiment (al_dcic_views.py), both grids; one shard per
# array task, then one merge job. Submit from $EUEVAL_WORKDIR:
#   sbatch --array=0-15 bridge/al_dcic_views.sbatch                                   (env MODES, OUTDIR, NSHARDS)
#   sbatch --dependency=afterok:<array id> --export=ALL,MERGE=1 bridge/al_dcic_views.sbatch      (env MERGED)
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
REB=$EUEVAL_WORKDIR
OUTDIR="${OUTDIR:-$REB/reports/al_dcic_views}"
mkdir -p "$OUTDIR"
cd $EUEVAL_PROBLY_RECORD
PY=$EUEVAL_PROBLY_RECORD/.venv/bin/python
S="${SCRIPT:-$REB/bridge/al_dcic_views.py}"
if [[ "${MERGE:-0}" == 1 ]]; then
    exec "$PY" "$S" --merge "$OUTDIR" --out "${MERGED:-$REB/reports/al_dcic_views.csv}"
fi
exec "$PY" "$S" --modes ${MODES:-soft majority} --shard "$SLURM_ARRAY_TASK_ID" \
    --nshards "${NSHARDS:-$SLURM_ARRAY_TASK_COUNT}" --out "$OUTDIR/shard_${SLURM_ARRAY_TASK_ID}.csv"
