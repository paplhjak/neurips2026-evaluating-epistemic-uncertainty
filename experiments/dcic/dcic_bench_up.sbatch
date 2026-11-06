#!/bin/bash
#SBATCH --job-name=dcicup
#SBATCH --mem=64G
#SBATCH --output=logs/dcicup_%A-%a.log
#SBATCH --error=logs/dcicup_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition (experiments/README.md)
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#
# DCIC runs on upstream probly 9b35ae48 (dcic_bench_up.py; SWAG). One array task per line of TASKFILE:
# "label dataset seed majority|soft [extra args]" (tasks/dcic_up_swag.txt, tasks/dcic_up_swag_treeversity.txt).
# Stage 1 trains and predicts with the interpreter of $EUEVAL_PROBLY_UPSTREAM (not modified); stage 2 runs
# the decomposition and metrics of the epistemic-eval fork against the per-seed oracle run, as dcic_bench.sbatch.
# Environment: TASKFILE (required), OUT_ROOT (default $EUEVAL_WORKDIR/runs_dcic_up).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=4
REB=$EUEVAL_WORKDIR
UP=$EUEVAL_PROBLY_UPSTREAM
TASKFILE="${TASKFILE:?set TASKFILE}"
OUT_ROOT="${OUT_ROOT:-$REB/runs_dcic_up}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
read -r LABEL DS SEED TL EXTRA <<< "$LINE"
[[ -n "$TL" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID in $TASKFILE" >&2; exit 1; }
case "$TL" in majority) KIND=hard ;; soft) KIND=soft ;; *) echo "bad train labels '$TL'" >&2; exit 1 ;; esac
echo "=== dcic_bench_up label=${LABEL} dataset=${DS} seed=${SEED} train_labels=${TL} extra=${EXTRA:-} host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

PYTHONPATH=$UP/src "$UP/.venv/bin/python" "$REB/bridge/dcic_bench_up.py" --label "$LABEL" --dataset "$DS" \
    --seed "$SEED" --train-labels "$TL" --num-workers 8 --out-root "$OUT_ROOT" ${EXTRA:-}

RUN_DIR="$OUT_ROOT/20261020_up_${LABEL}_${KIND}_${DS}_seed${SEED}"
[[ -f "$RUN_DIR/predictions.npz" ]] || { echo "stage 1 output missing: $RUN_DIR" >&2; exit 1; }
if [[ -f "$RUN_DIR/metrics_zero_one.json" ]]; then
    echo "metrics exist, skip stage 2"; echo "DCIC UP ${LABEL} ${KIND} ${DS} seed${SEED} COMPLETE"; exit 0
fi
cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active --frozen  # never re-lock the read-only fork
ORACLE_RUN="$EUEVAL_PROBLY_RECORD/experiments/epistemic_eval/runs/20260504_main_oracle_${DS}_seed${SEED}"
[[ -d "$ORACLE_RUN" ]] || { echo "oracle run missing: $ORACLE_RUN" >&2; exit 1; }
python -m experiments.epistemic_eval.scripts.compute_decomposition --run "$RUN_DIR"
for LOSS in cross_entropy zero_one; do
    python -m experiments.epistemic_eval.scripts.compute_metrics --run "$RUN_DIR" --loss "$LOSS" --oracle-run "$ORACLE_RUN"
done
echo "DCIC UP ${LABEL} ${KIND} ${DS} seed${SEED} COMPLETE"
