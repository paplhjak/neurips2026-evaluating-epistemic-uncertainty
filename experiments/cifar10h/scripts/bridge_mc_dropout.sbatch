#!/bin/bash
#SBATCH --job-name=wandb_bridge
#SBATCH --mem=64G
#SBATCH --output=logs/bridge_%A-%a.log
#SBATCH --error=logs/bridge_%A-%a.log
##SBATCH --partition=gpufast  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --array=1-3
#
# MC-Dropout (the fork-of-record's mc_dropout method config, p = 0.1) on the W&B base checkpoints of the probly
# CIFAR-10 benchmark, seeds 1-3 (array index = seed), evaluated on CIFAR-10H with the fork-of-record's pipeline
# (its cluster/slurm/run_grid.sh) with two changes:
#   1. --classifier-state-dict-path points at the converted W&B checkpoint;
#   2. --run-dir writes into $EUEVAL_WORKDIR/runs/, so nothing is written inside the checkout.
# Stages: fit_uncertainty, extract_uncertainties, compute_decomposition, compute_metrics (cross-entropy and 0/1 loss,
# against the CIFAR-10H oracle run of the checkout). Runs in an ephemeral uv venv built from the checkout's uv.lock.

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
cd $EUEVAL_PROBLY_RECORD

VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active

SEED=${SLURM_ARRAY_TASK_ID}   # W&B benchmark seeds 1-3
REB=$EUEVAL_WORKDIR
ART=$REB/artifacts/base_resnet18_cifar10_${SEED}_v0/base_resnet18_cifar10_${SEED}.pt
CLS=$REB/classifiers/base_wandb_seed${SEED}.pth
mkdir -p "$REB/classifiers" "$REB/runs"

# Convert W&B checkpoint ({model_state_dict, config, metrics}) to the
# train_classifier convention ({"state_dict": ...}) that
# fit_uncertainty._load_classifier_state_dict expects.
python - <<PYEOF
import pathlib
import torch

src = pathlib.Path("${ART}")
dst = pathlib.Path("${CLS}")
blob = torch.load(src, map_location="cpu", weights_only=False)
sd = blob["model_state_dict"]
assert isinstance(sd, dict) and "conv1.weight" in sd, sorted(sd)[:5]
torch.save(
    {
        "state_dict": sd,
        "wandb_source": "probly/cifar10-benchmark/base_resnet18_cifar10_${SEED}:v0",
        "wandb_metrics": blob.get("metrics"),
    },
    dst,
)
print("converted", dst, flush=True)
PYEOF

DATASET_CONFIG="experiments/epistemic_eval/configs/datasets/cifar10h.yaml"
METHOD_CONFIG="experiments/epistemic_eval/configs/methods/mc_dropout.yaml"
RUN_DIR="$REB/runs/20260724_wandb_mc_dropout_cifar10h_seed${SEED}"

shopt -s nullglob
ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_cifar10h_seed0)
shopt -u nullglob
if [[ ${#ORACLE_CANDIDATES[@]} -eq 0 ]]; then
    echo "ERROR: no cifar10h oracle run found in the archive." >&2
    exit 1
fi
ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"

echo "============================================================"
echo " bridge_mc_dropout  seed=${SEED}"
echo "   classifier:  ${CLS}"
echo "   oracle_run:  ${ORACLE_RUN}"
echo "   run_dir:     ${RUN_DIR}"
echo "============================================================"

echo; echo "===== fit_uncertainty ====="
python -m experiments.epistemic_eval.scripts.fit_uncertainty \
    --method-config "${METHOD_CONFIG}" \
    --dataset-config "${DATASET_CONFIG}" \
    --seed "${SEED}" \
    --run-dir "${RUN_DIR}" \
    --classifier-state-dict-path "${CLS}"

echo; echo "===== extract_uncertainties ====="
python -m experiments.epistemic_eval.scripts.extract_uncertainties \
    --run "${RUN_DIR}"

echo; echo "===== compute_decomposition ====="
python -m experiments.epistemic_eval.scripts.compute_decomposition \
    --run "${RUN_DIR}"

for LOSS in cross_entropy zero_one; do
    echo; echo "===== compute_metrics (loss=${LOSS}) ====="
    python -m experiments.epistemic_eval.scripts.compute_metrics \
        --run "${RUN_DIR}" \
        --loss "${LOSS}" \
        --oracle-run "${ORACLE_RUN}"
done

for LOSS in cross_entropy zero_one; do
    METRICS_JSON="${RUN_DIR}/metrics_${LOSS}.json"
    if [[ -f "${METRICS_JSON}" ]]; then
        echo; echo "----- ${METRICS_JSON} -----"
        cat "${METRICS_JSON}"
    fi
done
