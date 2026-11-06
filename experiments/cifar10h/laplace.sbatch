#!/bin/bash
#SBATCH --job-name=wandb_laplace
#SBATCH --mem=64G
#SBATCH --output=logs/laplace_%j.log
#SBATCH --error=logs/laplace_%j.log
##SBATCH --partition=gpufast  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#
# Last-layer Laplace (KRON) of the CIFAR-10 pool x seeds 1-3 on CIFAR-10H. Stage 1 in the benchmark env, the env that
# fitted the posterior, writes predictions.npz (laplace_bridge.py); stage 2 runs the fork-of-record's decomposition and
# metrics (cross-entropy and 0/1 loss).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR

# Stage 1: benchmark-native extraction (the env that fitted the posterior).
PYTHONPATH=$EUEVAL_PROBLY_BENCH/src \
    $EUEVAL_PROBLY_BENCH/.venv/bin/python "$REB/bridge/laplace_bridge.py"

# Stage 2: decomposition and metrics of the fork-of-record, in an ephemeral uv venv from the checkout's uv.lock, as in
# the other bridges.
cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-laplace"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active

shopt -s nullglob
ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_cifar10h_seed0)
shopt -u nullglob
ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"

for SEED in 1 2 3; do
    RUN_DIR="$REB/runs/20260724_wandb_laplace_cifar10h_seed${SEED}"
    python -m experiments.epistemic_eval.scripts.compute_decomposition --run "${RUN_DIR}"
    for LOSS in cross_entropy zero_one; do
        python -m experiments.epistemic_eval.scripts.compute_metrics \
            --run "${RUN_DIR}" --loss "${LOSS}" --oracle-run "${ORACLE_RUN}"
        echo "----- ${RUN_DIR}/metrics_${LOSS}.json -----"
        cat "${RUN_DIR}/metrics_${LOSS}.json" || true
        echo
    done
done
