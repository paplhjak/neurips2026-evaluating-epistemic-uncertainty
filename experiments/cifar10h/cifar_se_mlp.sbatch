#!/bin/bash
#SBATCH --job-name=cifarsemlp
#SBATCH --mem=48G
#SBATCH --output=logs/cifarsemlp_%A-%a.log
#SBATCH --error=logs/cifarsemlp_%A-%a.log
##SBATCH --partition=gpu  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=6:00:00
#
# CIFAR-10H SubEnsemble with MLP heads (cifar_se_mlp.py); array index = seed (1-3). Stage 1 with the fork checkout
# ($EUEVAL_PROBLY_FORK/src on PYTHONPATH, the interpreter of the upstream venv): test predictions and OOD scores;
# stage 2: the fork-of-record's decomposition and metrics against the CIFAR-10H oracle, as for every CIFAR-10H run.
# EXTRA: further arguments of cifar_se_mlp.py.
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
REB=$EUEVAL_WORKDIR
FORK=$EUEVAL_PROBLY_FORK
PY=$EUEVAL_PROBLY_UPSTREAM/.venv/bin/python
SEED=$SLURM_ARRAY_TASK_ID
echo "=== cifar_se_mlp seed=$SEED fork=$(git -C $FORK rev-parse --short=8 HEAD) host=$(hostname) ==="
PYTHONPATH=$FORK/src "$PY" "$REB/bridge/cifar_se_mlp.py" --seed "$SEED" ${EXTRA:-}
RUN_DIR="$REB/runs_cifar_se_mlp/20261022_wandb_subensemble_cifar10h_seed${SEED}"
[[ -f "$RUN_DIR/predictions.npz" ]] || { echo "stage 1 output missing" >&2; exit 1; }
[[ -f "$RUN_DIR/metrics_zero_one.json" ]] && { echo "metrics exist"; exit 0; }
cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active --frozen
ORACLE_RUN=$EUEVAL_PROBLY_RECORD/experiments/epistemic_eval/runs/20260505_main_oracle_cifar10h_seed0
python -m experiments.epistemic_eval.scripts.compute_decomposition --run "$RUN_DIR"
for LOSS in cross_entropy zero_one; do
    python -m experiments.epistemic_eval.scripts.compute_metrics --run "$RUN_DIR" --loss "$LOSS" --oracle-run "$ORACLE_RUN"
done
echo "CIFAR SE MLP seed${SEED} COMPLETE (stage 2)"
