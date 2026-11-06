#!/bin/bash
#SBATCH --job-name=dcicbench
#SBATCH --mem=64G
#SBATCH --output=logs/dcicbench_%A-%a.log
#SBATCH --error=logs/dcicbench_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition (experiments/README.md)
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=23:00:00
#
# Benchmark-native DCIC methods: one (label, dataset, seed) per array task, read from TASKFILE
# (default bridge/dcic_bench_tasks.txt, or bridge/dcic_bench_soft_tasks.txt for TRAIN_LABELS=soft;
# lines "label dataset seed"). Stage 1 trains and exports with dcic_bench.py in the probly benchmark
# environment; stage 2 runs compute_decomposition and compute_metrics (log and 0/1 loss) of the
# epistemic-eval fork against the per-seed oracle run, in a per-job uv venv (Python 3.13).
# Environment: TRAIN_LABELS (majority | soft), TASKFILE, OUT_ROOT, EXTRA (further dcic_bench.py flags).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR
TRAIN_LABELS="${TRAIN_LABELS:-majority}"  # majority: one label per image; soft: annotator distribution
case "$TRAIN_LABELS" in  # default task list per mode (soft: 8 real datasets only, 216 lines)
    soft) TASKFILE="${TASKFILE:-$REB/bridge/dcic_bench_soft_tasks.txt}" ;;
    *)    TASKFILE="${TASKFILE:-$REB/bridge/dcic_bench_tasks.txt}" ;;
esac
EXTRA="${EXTRA:-}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
read -r LABEL DS SEED <<< "$LINE"
[[ -n "$SEED" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID in $TASKFILE" >&2; exit 1; }
echo "=== dcic_bench label=${LABEL} dataset=${DS} seed=${SEED} train_labels=${TRAIN_LABELS} extra=${EXTRA} host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

case "$TRAIN_LABELS" in  # must match run_name() / OUT_ROOT in dcic_bench.py
    majority) OUT_ROOT="${OUT_ROOT:-$REB/runs_dcic}";            RUN_NAME="20260906_bench_${LABEL}_${DS}_seed${SEED}" ;;
    soft)     OUT_ROOT="${OUT_ROOT:-$REB/runs_dcic_labels}";   RUN_NAME="20261001_lbl_${LABEL}_soft_${DS}_seed${SEED}" ;;
    *) echo "TRAIN_LABELS must be majority or soft, got '$TRAIN_LABELS'" >&2; exit 1 ;;
esac
PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python \
    "$REB/bridge/dcic_bench.py" --label "$LABEL" --dataset "$DS" --seed "$SEED" \
    --num-workers 8 --out-root "$OUT_ROOT" --train-labels "$TRAIN_LABELS" ${EXTRA}

RUN_DIR="$OUT_ROOT/$RUN_NAME"
[[ -f "$RUN_DIR/predictions.npz" ]] || { echo "stage 1 output missing: $RUN_DIR" >&2; exit 1; }
if [[ -f "$RUN_DIR/metrics_zero_one.json" ]]; then
    echo "metrics exist, skip stage 2"; echo "DCIC BENCH ${LABEL} ${DS} seed${SEED} COMPLETE"; exit 0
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
echo "DCIC BENCH ${LABEL} ${DS} seed${SEED} COMPLETE"
