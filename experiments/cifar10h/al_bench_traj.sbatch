#!/bin/bash
#SBATCH --job-name=albench
#SBATCH --mem=64G
#SBATCH --output=logs/albench_%A-%a.log
#SBATCH --error=logs/albench_%A-%a.log
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#
# Benchmark-native active-learning trajectory (DRIVER: al_bench.py or al_swag.py), or the round-0 job when ROUNDS=0,
# plus the CIFAR-10H regret evaluation of every written round in the fork-of-record env. Task mapping via the ARMS and
# SEEDS environment lists (parallel arrays, one entry per array task). Partition and time limit are given on the
# sbatch command line by submit_al_bench.sh, submit_au_wave.sh and submit_loss_wave.sh (V100 partitions only).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR
ROUNDS="${ROUNDS:-9}"
DRIVER="${DRIVER:-al_bench.py}"

IFS=' ' read -r -a ARM_ARR <<< "${ARMS}"
IFS=' ' read -r -a SEED_ARR <<< "${SEEDS}"
ARM="${ARM_ARR[$SLURM_ARRAY_TASK_ID]}"
SEED="${SEED_ARR[$SLURM_ARRAY_TASK_ID]}"
echo "=== al_bench arm=${ARM} seed=${SEED} rounds=${ROUNDS} host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true

# ---------------- stage 1: trajectory in the benchmark env ----------------
PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python \
    "$REB/bridge/${DRIVER}" --arm "${ARM}" --seed "${SEED}" \
    --init-size 1000 --acq-size 1000 --rounds "${ROUNDS}" --epochs 200 \
    --num-workers 8 --out-root "$REB/al/prod"

# ---------------- stage 2: regret evaluation in the fork-of-record env ----
cd $EUEVAL_PROBLY_RECORD
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active
ORACLE_RUN="$EUEVAL_PROBLY_RECORD/experiments/epistemic_eval/runs/20260505_main_oracle_cifar10h_seed0"

for R in $(seq 0 "${ROUNDS}"); do
    RUN_DIR="$REB/al/regret/20260725_al_${ARM}_seed${SEED}_r${R}"
    if [[ -f "${RUN_DIR}/metrics_zero_one.json" ]]; then
        echo "skip $(basename "${RUN_DIR}") (metrics exist)"; continue
    fi
    if [[ ! -f "${RUN_DIR}/predictions.npz" ]]; then
        echo "ERROR: ${RUN_DIR}/predictions.npz missing" >&2; exit 1
    fi
    python -m experiments.epistemic_eval.scripts.compute_decomposition --run "${RUN_DIR}"
    for LOSS in cross_entropy zero_one; do
        python -m experiments.epistemic_eval.scripts.compute_metrics \
            --run "${RUN_DIR}" --loss "${LOSS}" --oracle-run "${ORACLE_RUN}"
    done
done
echo "AL BENCH ${ARM} seed${SEED} rounds=${ROUNDS} COMPLETE"
