#!/bin/bash
#SBATCH --job-name=wandb_core
#SBATCH --mem=64G
#SBATCH --output=logs/core_%A-%a.log
#SBATCH --error=logs/core_%A-%a.log
##SBATCH --partition=gpufast  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --array=0-11
#
# Deep Ensemble, Evidential, DDU and MC-Dropout p = 0.5 x seeds 1-3 on the W&B checkpoints of the probly CIFAR-10
# benchmark, evaluated on CIFAR-10H with the fork-of-record's pipeline in an ephemeral uv venv. build_handles.py
# prepares the method handles and the ensemble member files beforehand; no network is trained here.
#
#   METHOD_IDX = task / 3 -> (ensemble, evidential, ddu, mc_dropout_p05)
#   SEED       = task % 3 + 1  (W&B seeds are 1-3)

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd $EUEVAL_PROBLY_RECORD

VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active

METHODS=("ensemble" "evidential" "ddu" "mc_dropout_p05")
METHOD_IDX=$(( SLURM_ARRAY_TASK_ID / 3 ))
SEED=$(( SLURM_ARRAY_TASK_ID % 3 + 1 ))
METHOD="${METHODS[$METHOD_IDX]}"

REB=$EUEVAL_WORKDIR
RUN_DIR="$REB/runs/20260724_wandb_${METHOD}_cifar10h_seed${SEED}"

shopt -s nullglob
ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_cifar10h_seed0)
shopt -u nullglob
ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"

echo "=== wandb_core method=${METHOD} seed=${SEED} run_dir=${RUN_DIR} oracle=${ORACLE_RUN} ==="

if [[ "${METHOD}" == "ensemble" ]]; then
    # fit loads the 5 member checkpoints (no training) via
    # ensemble_classifier_paths in the dataset-config variant.
    python -m experiments.epistemic_eval.scripts.fit_uncertainty \
        --method-config experiments/epistemic_eval/configs/methods/ensemble.yaml \
        --dataset-config "$REB/bridge/cifar10h_wandb_ensemble_seed${SEED}.yaml" \
        --seed "${SEED}" \
        --run-dir "${RUN_DIR}"
else
    if [[ ! -f "${RUN_DIR}/method.pth" ]]; then
        echo "ERROR: pre-built handle missing at ${RUN_DIR}/method.pth (run build_handles.py first)" >&2
        exit 1
    fi
fi

echo "===== extract_uncertainties ====="
python -m experiments.epistemic_eval.scripts.extract_uncertainties --run "${RUN_DIR}"

echo "===== compute_decomposition ====="
python -m experiments.epistemic_eval.scripts.compute_decomposition --run "${RUN_DIR}"

for LOSS in cross_entropy zero_one; do
    echo "===== compute_metrics (${LOSS}) ====="
    python -m experiments.epistemic_eval.scripts.compute_metrics \
        --run "${RUN_DIR}" --loss "${LOSS}" --oracle-run "${ORACLE_RUN}"
done

for LOSS in cross_entropy zero_one; do
    echo "----- ${RUN_DIR}/metrics_${LOSS}.json -----"
    cat "${RUN_DIR}/metrics_${LOSS}.json" || true
    echo
done
