#!/bin/bash
#SBATCH --job-name=nviews2
##SBATCH --partition=cpu,cpufast  # cluster-specific: set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=3:50:00
#SBATCH --output=logs/nviews2_%A-%a.log
# Per-run views (notion_views_v2.py: selective and generalized areas); one shard per array task.
# Submit from $EUEVAL_WORKDIR:
#   sbatch --array=0-15 bridge/notion_views_v2.sbatch   (env FAMILIES, OUTDIR)
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
OUTDIR="${OUTDIR:-$EUEVAL_WORKDIR/reports/notion_views_v2}"
mkdir -p "$OUTDIR"
cd $EUEVAL_PROBLY_RECORD
exec $EUEVAL_PROBLY_RECORD/.venv/bin/python $EUEVAL_WORKDIR/bridge/notion_views_v2.py \
    --families ${FAMILIES:-cifar_static cifar_al dcic_archive dcic_bench} \
    --shard "$SLURM_ARRAY_TASK_ID" --nshards "$SLURM_ARRAY_TASK_COUNT" \
    --out "$OUTDIR/shard_${SLURM_ARRAY_TASK_ID}.csv"
