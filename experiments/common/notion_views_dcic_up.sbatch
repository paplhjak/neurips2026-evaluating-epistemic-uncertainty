#!/bin/bash
#SBATCH --job-name=nviewsup
##SBATCH --partition=cpu,cpufast  # cluster-specific: set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=3:50:00
#SBATCH --output=logs/nviewsup_%A-%a.log
# Views of the DCIC runs on upstream probly (notion_views_dcic_up.py); one shard per array task.
# Submit from $EUEVAL_WORKDIR:
#   sbatch --array=0-3 bridge/notion_views_dcic_up.sbatch   (env OUTDIR, FAMILIES)
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2
OUTDIR="${OUTDIR:-$EUEVAL_WORKDIR/reports/notion_views_dcic_up}"
mkdir -p "$OUTDIR"
cd $EUEVAL_PROBLY_RECORD
exec $EUEVAL_PROBLY_RECORD/.venv/bin/python $EUEVAL_WORKDIR/bridge/notion_views_dcic_up.py \
    --families ${FAMILIES:-dcic_up} \
    --shard "$SLURM_ARRAY_TASK_ID" --nshards "$SLURM_ARRAY_TASK_COUNT" \
    --out "$OUTDIR/shard_${SLURM_ARRAY_TASK_ID}.csv"
