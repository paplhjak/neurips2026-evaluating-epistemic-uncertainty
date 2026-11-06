#!/bin/bash
#SBATCH --job-name=tcscaled
##SBATCH --partition=cpu,cpufast  # cluster-specific: set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=3:50:00
#SBATCH --output=logs/tcscaled_%A-%a.log
# Pareto gaps of the pair on standardized estimates (true_components_pareto_scaled.py); one shard per array task.
# Same environment as true_components_pareto.sbatch. Submit from $EUEVAL_WORKDIR:
#   sbatch --array=0-23 --export=ALL,OUTDIR=<abs dir>,RUNS=<abs runs.csv> bridge/true_components_pareto_scaled.sbatch
# env: OUTDIR (absolute), RUNS (absolute path of the CSV with the columns run and loss), NSHARDS (default: the array
# size), EXTRA (further arguments, e.g. --grids raw91 z91 z361)
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID:-x}_${SLURM_ARRAY_TASK_ID:-0}"
OUTDIR="${OUTDIR:?set OUTDIR}"
RUNS="${RUNS:?set RUNS}"
mkdir -p "$OUTDIR"
cd $EUEVAL_PROBLY_RECORD
exec $EUEVAL_PROBLY_RECORD/.venv/bin/python $EUEVAL_WORKDIR/bridge/true_components_pareto_scaled.py \
    --runs "$RUNS" --shard "${SLURM_ARRAY_TASK_ID:-0}" --nshards "${NSHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}" \
    --out "$OUTDIR/shard_${SLURM_ARRAY_TASK_ID:-0}.csv" ${EXTRA:-}
