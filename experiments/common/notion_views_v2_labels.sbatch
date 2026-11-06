#!/bin/bash
#SBATCH --job-name=nviews2lbl
##SBATCH --partition=cpu,cpufast  # cluster-specific: set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=3:50:00
#SBATCH --output=logs/nviews2_%A-%a.log
# Views with the DCIC label-protocol inventories (notion_views_v2_labels.py: dcic_labels, dcic_labels_control,
# dcic_rerun, besides those of notion_views_v2.py); one shard per array task. Submit from $EUEVAL_WORKDIR:
#   sbatch --array=0-15 --export=ALL,FAMILIES="dcic_labels dcic_labels_control dcic_rerun",OUTDIR=<abs dir> \
#       bridge/notion_views_v2_labels.sbatch
# The default OUTDIR and log name are those of notion_views_v2.sbatch; set OUTDIR to keep the shards apart.
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
OUTDIR="${OUTDIR:-$EUEVAL_WORKDIR/reports/notion_views_v2}"
mkdir -p "$OUTDIR"
cd $EUEVAL_PROBLY_RECORD
exec $EUEVAL_PROBLY_RECORD/.venv/bin/python $EUEVAL_WORKDIR/bridge/notion_views_v2_labels.py \
    --families ${FAMILIES:-cifar_static cifar_al dcic_archive dcic_bench} \
    --shard "$SLURM_ARRAY_TASK_ID" --nshards "$SLURM_ARRAY_TASK_COUNT" \
    --out "$OUTDIR/shard_${SLURM_ARRAY_TASK_ID}.csv"
