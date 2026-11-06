#!/bin/bash
#SBATCH --job-name=dcicalb
#SBATCH --mem=64G
#SBATCH --output=logs/dcicalb_%A-%a.log
#SBATCH --error=logs/dcicalb_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition (experiments/README.md)
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=23:00:00
#
# DCIC active-learning trajectory of a benchmark-native method (dcic_al_bench.py in the probly benchmark environment),
# then the regret evaluation of every exported round with the epistemic-eval fork (log and 0/1 loss).
# Task line from TASKFILE: "arm dataset seed". ROUNDS=0 runs the round-0 job (trains and caches the shared
# round-0 model, evaluates r0). Outputs: the one-label grid al_dcic_majority/{prod,regret}, regret tag
# 20261005_aldcicmaj; OUT_ROOT, REGRET_ROOT, REGRET_TAG and EXTRA override. Submitted by submit_dcic_al_native.sh.
# Resources as for dcic_bench.sbatch (8 CPUs, 64 GB).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR
OUT_ROOT="${OUT_ROOT:-$REB/al_dcic_majority/prod}"
REGRET_ROOT="${REGRET_ROOT:-$REB/al_dcic_majority/regret}"
REGRET_TAG="${REGRET_TAG:-20261005_aldcicmaj}"
TASKFILE="${TASKFILE:-$REB/bridge/dcic_al_tasks.txt}"
ROUNDS="${ROUNDS:-8}"
EXTRA="${EXTRA:-}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
read -r ARM DS SEED <<< "$LINE"
[[ -n "$SEED" ]] || { echo "no task line $SLURM_ARRAY_TASK_ID in $TASKFILE" >&2; exit 1; }
echo "=== dcic_al_bench arm=${ARM} dataset=${DS} seed=${SEED} rounds=${ROUNDS} host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python \
    "$REB/bridge/dcic_al_bench.py" --arm "$ARM" --dataset "$DS" --seed "$SEED" \
    --init-size 500 --acq-size 500 --rounds "$ROUNDS" --num-workers 8 \
    --out-root "$OUT_ROOT" --regret-root "$REGRET_ROOT" --regret-tag "$REGRET_TAG" ${EXTRA}

# ---------------- stage 2: fork metrics on every exported round -------------
cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active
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
echo "DCIC AL BENCH ${ARM} ${DS} seed${SEED} rounds=${ROUNDS} COMPLETE"
