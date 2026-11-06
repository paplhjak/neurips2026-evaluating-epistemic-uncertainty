#!/bin/bash
#SBATCH --job-name=dcicposthoc
#SBATCH --mem=48G
#SBATCH --output=logs/dcicposthoc_%A-%a.log
#SBATCH --error=logs/dcicposthoc_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition (experiments/README.md)
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#
# Post-hoc last-layer Laplace and DropConnect (p = 0.1) on the archived DCIC base networks (dcic_posthoc.py).
# One array task per dataset (DATASETS, space-separated; array index = position), 3 seeds x 2 methods each,
# then the decomposition and metrics (log and 0/1 loss) of the epistemic-eval fork on the exported run
# directories against the newest oracle run of the seed. Per-job uv venv of the fork, plus laplace-torch.
# Environment: DATASETS, OUT_ROOT (default $EUEVAL_WORKDIR/runs_dcic), EXTRA (further dcic_posthoc.py flags).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR
IFS=' ' read -r -a DS_ARR <<< "${DATASETS:-benthic dcic_synthetic mice_bone pig plankton quality_mri treeversity_1 treeversity_6 turkey}"
DS="${DS_ARR[${SLURM_ARRAY_TASK_ID:-0}]}"
EXTRA="${EXTRA:-}"
OUT_ROOT="${OUT_ROOT:-$REB/runs_dcic}"
echo "=== dcic_posthoc dataset=${DS} extra=${EXTRA} host=$(hostname) ==="

cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active
uv pip install laplace-torch==0.2.2.2 "curvlinops-for-pytorch==2.0.0" "backpack-for-pytorch==1.7.1" "asdfghjkl==0.1a4"
python "$REB/bridge/dcic_posthoc.py" --dataset "$DS" --out-root "$OUT_ROOT" ${EXTRA}

shopt -s nullglob
for RD in "$OUT_ROOT"/20260906_bench_laplace_${DS}_seed* "$OUT_ROOT"/20260906_bench_dropconnect_${DS}_seed*; do
    SEED=${RD##*_seed}
    [[ -f "$RD/metrics_zero_one.json" ]] && { echo "skip $(basename "$RD")"; continue; }
    ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_${DS}_seed${SEED})
    ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"
    python -m experiments.epistemic_eval.scripts.compute_decomposition --run "$RD"
    for LOSS in cross_entropy zero_one; do
        python -m experiments.epistemic_eval.scripts.compute_metrics --run "$RD" --loss "$LOSS" --oracle-run "$ORACLE_RUN"
    done
done
echo "DCIC POSTHOC ${DS} DONE"
