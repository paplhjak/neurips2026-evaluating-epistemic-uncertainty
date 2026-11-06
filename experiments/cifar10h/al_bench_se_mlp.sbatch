#!/bin/bash
#SBATCH --job-name=alsemlp
#SBATCH --mem=64G
#SBATCH --output=logs/alsemlp_%A-%a.log
#SBATCH --error=logs/alsemlp_%A-%a.log
##SBATCH --partition=gpu  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=16:00:00
#
# CIFAR-10 active-learning arm subensemble_eu with MLP heads (al_bench_se_mlp.py); array index = seed (1-3).
# Stage 1 with the fork checkout ($EUEVAL_PROBLY_FORK/src): 1,000 initial labels, 1,000 per round for ROUNDS rounds,
# EPOCHS epochs per retrain; stage 2: the fork-of-record's decomposition and metrics of every round against CIFAR-10H,
# as al_bench_traj.sbatch but with `uv sync --frozen` (the checkout is never modified).
# Environment: ARM (default subensemble_eu), ROUNDS (default 9), EPOCHS (default 200), OUT_ROOT and REGRET_ROOT.
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
REB=$EUEVAL_WORKDIR
FORK=$EUEVAL_PROBLY_FORK
PY=$EUEVAL_PROBLY_UPSTREAM/.venv/bin/python
ARM="${ARM:-subensemble_eu}"; SEED=$SLURM_ARRAY_TASK_ID
ROUNDS="${ROUNDS:-9}"; EPOCHS="${EPOCHS:-200}"
REGRET_ROOT="${REGRET_ROOT:-$REB/al_se_mlp/regret}"; OUT_ROOT="${OUT_ROOT:-$REB/al_se_mlp/prod}"
echo "=== al_bench_se_mlp arm=$ARM seed=$SEED rounds=$ROUNDS epochs=$EPOCHS fork=$(git -C $FORK rev-parse --short=8 HEAD) host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
PYTHONPATH=$FORK/src "$PY" "$REB/bridge/al_bench_se_mlp.py" --arm "$ARM" --seed "$SEED" --init-size 1000 --acq-size 1000 \
    --rounds "$ROUNDS" --epochs "$EPOCHS" --num-workers 8 --out-root "$OUT_ROOT" --regret-root "$REGRET_ROOT" --regret-prefix 20261022
cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active --frozen
ORACLE_RUN="$EUEVAL_PROBLY_RECORD/experiments/epistemic_eval/runs/20260505_main_oracle_cifar10h_seed0"
for R in $(seq 0 "$ROUNDS"); do
    RUN_DIR="$REGRET_ROOT/20261022_al_${ARM}_seed${SEED}_r${R}"
    [[ -f "$RUN_DIR/metrics_zero_one.json" ]] && { echo "skip r$R"; continue; }
    [[ -f "$RUN_DIR/predictions.npz" ]] || { echo "ERROR: $RUN_DIR/predictions.npz missing" >&2; exit 1; }
    python -m experiments.epistemic_eval.scripts.compute_decomposition --run "$RUN_DIR"
    for LOSS in cross_entropy zero_one; do
        python -m experiments.epistemic_eval.scripts.compute_metrics --run "$RUN_DIR" --loss "$LOSS" --oracle-run "$ORACLE_RUN"
    done
done
echo "AL SE MLP $ARM seed$SEED rounds=$ROUNDS COMPLETE"
