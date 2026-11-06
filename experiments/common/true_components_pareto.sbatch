#!/bin/bash
#SBATCH --job-name=tcpareto
##SBATCH --partition=cpu,cpufast  # cluster-specific: set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=3:50:00
#SBATCH --output=logs/tcpareto_%A-%a.log
# True components and Pareto gaps (true_components_pareto.py); one shard per array task. Submit from $EUEVAL_WORKDIR:
#   sbatch --array=0-47 --export=ALL,OUTDIR=<abs dir> bridge/true_components_pareto.sbatch
# env: OUTDIR (absolute), DATASETS (default "cifar dcic appa"), APPA_TAG (default 20261021), NSHARDS (default: the
# array size), EXTRA (further arguments, e.g. --no-gap)
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}"
OUTDIR="${OUTDIR:?set OUTDIR}"
mkdir -p "$OUTDIR"
cd $EUEVAL_PROBLY_RECORD
exec $EUEVAL_PROBLY_RECORD/.venv/bin/python $EUEVAL_WORKDIR/bridge/true_components_pareto.py \
    --datasets ${DATASETS:-cifar dcic appa} --appa-tag "${APPA_TAG:-20261021}" \
    --shard "${SLURM_ARRAY_TASK_ID:-0}" --nshards "${NSHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}" \
    --out "$OUTDIR/shard_${SLURM_ARRAY_TASK_ID:-0}.csv" ${EXTRA:-}
