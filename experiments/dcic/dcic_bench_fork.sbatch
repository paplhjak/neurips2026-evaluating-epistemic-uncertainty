#!/bin/bash
#SBATCH --job-name=dcicfk
#SBATCH --mem=64G
#SBATCH --output=logs/dcicfk_%A-%a.log
#SBATCH --error=logs/dcicfk_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition (experiments/README.md)
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#
# DCIC runs of MFVI and SubEnsemble on the rerun branch of probly (dcic_bench_fork.py). One array task per line
# of TASKFILE: "label dataset seed majority|soft variant|- [extra args]" (tasks/dcic_fk_sweep.txt for the
# validation sweep, tasks/dcic_fk_bayesian.txt and tasks/dcic_fk_subensemble.txt for the runs). Stage 1 trains with
# $EUEVAL_PROBLY_FORK/src on PYTHONPATH and the interpreter of the upstream venv (not modified); stage 2 (STAGE2=1,
# the default) runs the decomposition and metrics of the epistemic-eval fork, as dcic_bench_up.sbatch.
# Environment: TASKFILE (required), OUT_ROOT (default $EUEVAL_WORKDIR/runs_dcic_fork), STAGE2.

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
REB=$EUEVAL_WORKDIR
FORK=$EUEVAL_PROBLY_FORK
PY=$EUEVAL_PROBLY_UPSTREAM/.venv/bin/python
TASKFILE="${TASKFILE:?set TASKFILE}"
OUT_ROOT="${OUT_ROOT:-$REB/runs_dcic_fork}"
STAGE2="${STAGE2:-1}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
read -r LABEL DS SEED TL VARIANT EXTRA <<< "$LINE"
[[ -n "$VARIANT" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID in $TASKFILE" >&2; exit 1; }
case "$TL" in majority) KIND=hard ;; soft) KIND=soft ;; *) echo "bad train labels '$TL'" >&2; exit 1 ;; esac
[[ "$VARIANT" == "-" ]] && VARIANT=""
echo "=== dcic_bench_fork label=${LABEL} dataset=${DS} seed=${SEED} train_labels=${TL} variant=${VARIANT} extra=${EXTRA:-} branch=$(git -C $FORK rev-parse --abbrev-ref HEAD)@$(git -C $FORK rev-parse --short=8 HEAD) host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

PYTHONPATH=$FORK/src "$PY" "$REB/bridge/dcic_bench_fork.py" --label "$LABEL" --dataset "$DS" --seed "$SEED" \
    --train-labels "$TL" --num-workers 8 --out-root "$OUT_ROOT" --variant "$VARIANT" ${EXTRA:-}

RUN_DIR="$OUT_ROOT/20261021_fk_${LABEL}${VARIANT:+-$VARIANT}_${KIND}_${DS}_seed${SEED}"
[[ -f "$RUN_DIR/predictions.npz" ]] || { echo "stage 1 output missing: $RUN_DIR" >&2; exit 1; }
if [[ "$STAGE2" != "1" ]]; then
    echo "STAGE2=0, skip stage 2"; echo "DCIC FK ${LABEL} ${VARIANT} ${KIND} ${DS} seed${SEED} COMPLETE"; exit 0
fi
if [[ -f "$RUN_DIR/metrics_zero_one.json" ]]; then
    echo "metrics exist, skip stage 2"; echo "DCIC FK ${LABEL} ${VARIANT} ${KIND} ${DS} seed${SEED} COMPLETE"; exit 0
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
echo "DCIC FK ${LABEL} ${VARIANT} ${KIND} ${DS} seed${SEED} COMPLETE"
