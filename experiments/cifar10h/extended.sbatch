#!/bin/bash
#SBATCH --job-name=wandb_ext
#SBATCH --mem=64G
#SBATCH --output=logs/extended_%j.log
#SBATCH --error=logs/extended_%j.log
##SBATCH --partition=gpufast  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=3:30:00
#
# Benchmark-native methods of the CIFAR-10 pool (sngp, batchensemble, het_net, bayesian, dropconnect, subensemble,
# postnet, natpn) x seeds 1-3 on CIFAR-10H, one job. Stage 1 in the benchmark env writes predictions.npz; stage 2 runs
# the fork-of-record's decomposition and metrics (cross-entropy and 0/1 loss) in an ephemeral uv venv.

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR

# Stage 1: benchmark-native extraction (canonical checkpoint reload + probly representer API), extended_bridge.py.
PYTHONPATH=$EUEVAL_PROBLY_BENCH/src \
    $EUEVAL_PROBLY_BENCH/.venv/bin/python "$REB/bridge/extended_bridge.py"

# Stage 2: decomposition and metrics of the fork-of-record.
cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-ext"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active

shopt -s nullglob
ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_cifar10h_seed0)
shopt -u nullglob
ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"

for LABEL in sngp batchensemble het_net bayesian dropconnect subensemble postnet natpn; do
    for SEED in 1 2 3; do
        RUN_DIR="$REB/runs/20260724_wandb_${LABEL}_cifar10h_seed${SEED}"
        if [[ ! -f "${RUN_DIR}/predictions.npz" ]]; then
            echo "WARN: missing ${RUN_DIR}/predictions.npz — extraction failed?" >&2
            continue
        fi
        python -m experiments.epistemic_eval.scripts.compute_decomposition --run "${RUN_DIR}"
        for LOSS in cross_entropy zero_one; do
            python -m experiments.epistemic_eval.scripts.compute_metrics \
                --run "${RUN_DIR}" --loss "${LOSS}" --oracle-run "${ORACLE_RUN}"
        done
        echo "=== ${LABEL} seed${SEED} done ==="
    done
done
echo "EXTENDED PANEL COMPLETE"
