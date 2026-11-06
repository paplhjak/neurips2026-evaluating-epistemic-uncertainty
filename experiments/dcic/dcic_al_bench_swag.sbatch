#!/bin/bash
#SBATCH --job-name=dcicalsw
#SBATCH --mem=64G
#SBATCH --output=logs/dcicalsw_%A-%a.log
#SBATCH --error=logs/dcicalsw_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition (experiments/README.md)
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=23:00:00
#
# DCIC active-learning trajectory of SWAG on upstream probly 9b35ae48 (dcic_al_bench_swag.py), then the regret
# evaluation of every round with the epistemic-eval fork, as in dcic_al_bench.sbatch. Task line "arm dataset seed";
# ROUNDS=0 runs the round-0 job; INIT and ACQ set the budget (default 500; Benthic 250); EXTRA passes further flags
# (--al-labels soft for the annotator distribution). Outputs: al_dcic_swag/{prod,regret}, regret tag 20261021_aldcicsw
# (OUT_ROOT, REGRET_ROOT, REGRET_TAG override; the annotator-distribution runs use
# $EUEVAL_SCRATCH/neurips2026_al/al_dcic_swag_soft).
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
REB=$EUEVAL_WORKDIR
UP=$EUEVAL_PROBLY_UPSTREAM
OUT_ROOT="${OUT_ROOT:-$REB/al_dcic_swag/prod}"
REGRET_ROOT="${REGRET_ROOT:-$REB/al_dcic_swag/regret}"
REGRET_TAG="${REGRET_TAG:-20261021_aldcicsw}"
TASKFILE="${TASKFILE:?set TASKFILE}"
ROUNDS="${ROUNDS:-8}"
EXTRA="${EXTRA:-}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
read -r ARM DS SEED <<< "$LINE"
[[ -n "$SEED" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID in $TASKFILE" >&2; exit 1; }
echo "=== dcic_al_bench_swag arm=${ARM} dataset=${DS} seed=${SEED} rounds=${ROUNDS} extra=${EXTRA} host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
mkdir -p "$OUT_ROOT"
PYTHONPATH=$UP/src "$UP/.venv/bin/python" "$REB/bridge/dcic_al_bench_swag.py" --arm "$ARM" --dataset "$DS" \
    --seed "$SEED" --init-size "${INIT:-500}" --acq-size "${ACQ:-500}" --rounds "$ROUNDS" --num-workers 8 \
    --out-root "$OUT_ROOT" --regret-root "$REGRET_ROOT" --regret-tag "$REGRET_TAG" ${EXTRA}
cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active --frozen
shopt -s nullglob
ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_${DS}_seed${SEED})
shopt -u nullglob
[[ ${#ORACLE_CANDIDATES[@]} -gt 0 ]] || { echo "no oracle run for ${DS} seed${SEED}" >&2; exit 1; }
ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"
for R in $(seq 0 "$ROUNDS"); do
    RUN_DIR="$REGRET_ROOT/${REGRET_TAG}_${DS}_${ARM}_seed${SEED}_r${R}"
    if [[ -f "$RUN_DIR/metrics_zero_one.json" ]]; then echo "skip r$R (metrics exist)"; continue; fi
    [[ -f "$RUN_DIR/predictions.npz" ]] || { echo "missing $RUN_DIR/predictions.npz" >&2; exit 1; }
    python -m experiments.epistemic_eval.scripts.compute_decomposition --run "$RUN_DIR"
    for LOSS in cross_entropy zero_one; do
        python -m experiments.epistemic_eval.scripts.compute_metrics --run "$RUN_DIR" --loss "$LOSS" --oracle-run "$ORACLE_RUN"
    done
done
echo "DCIC AL SWAG ${ARM} ${DS} seed${SEED} rounds=${ROUNDS} COMPLETE"
