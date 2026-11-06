#!/bin/bash
#SBATCH --job-name=neurips2026
#SBATCH --mail-type=ALL
##SBATCH --mail-user=<your e-mail>  # set to receive the job e-mails
#SBATCH --mem=256gb
#SBATCH --output=logs/%x_%A-%a.log
#SBATCH --error=logs/%x_%A-%a.log
##SBATCH --partition=h200  # partition used for the paper's runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=17
#SBATCH --gres=gpu:1
#SBATCH --array=0-11
#
# CIFAR-10H grid: 4 methods x 3 seeds = 12 array tasks. Every method is refit for every seed with the method
# configs configs/methods/<method>.yaml and the dataset config configs/datasets/cifar10h.yaml.
#
# Task-id layout:
#     METHOD_IDX = SLURM_ARRAY_TASK_ID / 3
#     SEED       = SLURM_ARRAY_TASK_ID % 3
#     METHODS    = (mc_dropout, evidential, ddu, ensemble)
# so that
#     0..2  -> mc_dropout, seeds 0..2
#     3..5  -> evidential, seeds 0..2
#     6..8  -> ddu,        seeds 0..2
#     9..11 -> ensemble,   seeds 0..2
#
# Pipeline of one task:
#     (mc_dropout only) train the base classifier of this seed if it does not exist, then
#     fit_uncertainty -> extract_uncertainties -> compute_decomposition
#                     -> compute_metrics for the losses cross_entropy and zero_one
#
# Prerequisite: the oracle run of CIFAR-10H (compute_oracle with seed 0) exists under experiments/epistemic_eval/runs/.
# Environment: EUEVAL_PROBLY_RECORD is the upstream probly checkout with this overlay applied; it holds data/ and
# experiments/epistemic_eval/runs/. Submit from a directory that contains logs/.
#
# Every stage skips work whose cached output carries a matching config-hash sidecar, so a failed task can be rerun
# on its own: sbatch --array=K run_grid.sh

set -euo pipefail
cd "${EUEVAL_PROBLY_RECORD:?set EUEVAL_PROBLY_RECORD to the probly checkout with this overlay}"

# ---------------------------------------------------------------------
# Per-task virtual environment, built with uv from the checkout's pyproject.toml and removed on exit.
# ---------------------------------------------------------------------
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active

# ---------------------------------------------------------------------
# Task-id mapping.
# ---------------------------------------------------------------------
METHODS=("mc_dropout" "evidential" "ddu" "ensemble")
METHOD_IDX=$(( SLURM_ARRAY_TASK_ID / 3 ))
SEED=$(( SLURM_ARRAY_TASK_ID % 3 ))
METHOD="${METHODS[$METHOD_IDX]}"

DATASET_NAME="cifar10h"
DATASET_CONFIG="experiments/epistemic_eval/configs/datasets/cifar10h.yaml"
METHOD_CONFIG="experiments/epistemic_eval/configs/methods/${METHOD}.yaml"

if [[ ! -f "${METHOD_CONFIG}" ]]; then
    echo "ERROR: locked method config not found at ${METHOD_CONFIG}" >&2
    exit 1
fi
if [[ ! -f "${DATASET_CONFIG}" ]]; then
    echo "ERROR: dataset config not found at ${DATASET_CONFIG}" >&2
    exit 1
fi

PY="python"  # the per-task venv is now active.

TODAY="$(date -u +%Y%m%d)"
RUN_ID="${TODAY}_main_${METHOD}_${DATASET_NAME}_seed${SEED}"
RUN_DIR="experiments/epistemic_eval/runs/${RUN_ID}"

# ---------------------------------------------------------------------
# Oracle run. The CIFAR-10H test set and its annotator distribution p* are the same for every seed, and one oracle
# run holds the realized components for all losses, so every task reads the seed-0 oracle run (the most recent one
# if several exist).
# ---------------------------------------------------------------------
shopt -s nullglob
ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_${DATASET_NAME}_seed0)
shopt -u nullglob
if [[ ${#ORACLE_CANDIDATES[@]} -eq 0 ]]; then
    echo "ERROR: no oracle run found at experiments/epistemic_eval/runs/*_main_oracle_${DATASET_NAME}_seed0." >&2
    echo "       Run experiments.epistemic_eval.scripts.compute_oracle once before launching the grid." >&2
    exit 1
fi
ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"

# ---------------------------------------------------------------------
# Base classifier for mc_dropout.
#
# In full-network mode MC-Dropout does not train: fit_uncertainty loads the base classifier of this seed
# (runs/<date>_main_basecls_cifar10h_seed<N>/classifier.pth, written by train_classifier) and applies
# probly.method.dropout to it. The base classifier is trained here if no run exists yet.
#
# evidential, ddu and ensemble are in fit_uncertainty._FROM_SCRATCH_FULL_NETWORK_METHODS: they train from scratch
# inside fit_uncertainty and do not read a base classifier, so CLASSIFIER_PATH is not passed to them.
# ---------------------------------------------------------------------
shopt -s nullglob
BASECLS_CANDIDATES=(experiments/epistemic_eval/runs/*_main_basecls_${DATASET_NAME}_seed${SEED}/classifier.pth)
shopt -u nullglob

if [[ "${METHOD}" == "mc_dropout" ]]; then
    if [[ ${#BASECLS_CANDIDATES[@]} -eq 0 ]]; then
        echo
        echo "===== train_classifier (basecls on-demand for seed=${SEED}) ====="
        # train_classifier writes to runs/<YYYYMMDD>_main_basecls_cifar10h_seed<N>/ (make_run_id with
        # method "basecls").
        ${PY} -m experiments.epistemic_eval.scripts.train_classifier \
            --config "${DATASET_CONFIG}" \
            --seed "${SEED}"
        # Glob again now that the run exists.
        shopt -s nullglob
        BASECLS_CANDIDATES=(experiments/epistemic_eval/runs/*_main_basecls_${DATASET_NAME}_seed${SEED}/classifier.pth)
        shopt -u nullglob
    fi
    if [[ ${#BASECLS_CANDIDATES[@]} -eq 0 ]]; then
        echo "ERROR: basecls training did not produce classifier.pth for seed=${SEED}." >&2
        exit 1
    fi
    CLASSIFIER_PATH="${BASECLS_CANDIDATES[-1]}"
    BASECLS_RUN="$(dirname "${CLASSIFIER_PATH}")"
else
    # Placeholders for the log header; the methods that train from scratch do not use a base classifier.
    BASECLS_RUN="(unused; method retrains from scratch)"
    CLASSIFIER_PATH="/dev/null"
fi

echo "============================================================"
echo " run_grid.sh  (SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID})"
echo "   method:           ${METHOD}"
echo "   seed:             ${SEED}"
echo "   method_config:    ${METHOD_CONFIG}"
echo "   dataset_config:   ${DATASET_CONFIG}"
echo "   basecls_run:      ${BASECLS_RUN}"
echo "   oracle_run:       ${ORACLE_RUN}"
echo "   target run_dir:   ${RUN_DIR}"
echo "============================================================"

echo
echo "===== fit_uncertainty ====="
if [[ "${METHOD}" == "mc_dropout" ]]; then
    ${PY} -m experiments.epistemic_eval.scripts.fit_uncertainty \
        --method-config "${METHOD_CONFIG}" \
        --dataset-config "${DATASET_CONFIG}" \
        --seed "${SEED}" \
        --classifier-state-dict-path "${CLASSIFIER_PATH}"
else
    ${PY} -m experiments.epistemic_eval.scripts.fit_uncertainty \
        --method-config "${METHOD_CONFIG}" \
        --dataset-config "${DATASET_CONFIG}" \
        --seed "${SEED}"
fi

if [[ ! -d "${RUN_DIR}" ]]; then
    echo "ERROR: expected run_dir not found at ${RUN_DIR}; fit_uncertainty.py did not write where derived." >&2
    exit 1
fi

echo
echo "===== extract_uncertainties ====="
${PY} -m experiments.epistemic_eval.scripts.extract_uncertainties \
    --run "${RUN_DIR}"

echo
echo "===== compute_decomposition ====="
${PY} -m experiments.epistemic_eval.scripts.compute_decomposition \
    --run "${RUN_DIR}"

for LOSS in cross_entropy zero_one; do
    echo
    echo "===== compute_metrics (loss=${LOSS}) ====="
    ${PY} -m experiments.epistemic_eval.scripts.compute_metrics \
        --run "${RUN_DIR}" \
        --loss "${LOSS}" \
        --oracle-run "${ORACLE_RUN}"
done

echo
echo "============================================================"
echo " run_grid.sh: completed for method=${METHOD} seed=${SEED}"
echo "   metrics written under: ${RUN_DIR}"
echo "============================================================"

# Print the metrics files into the job log.
for LOSS in cross_entropy zero_one; do
    METRICS_JSON="${RUN_DIR}/metrics_${LOSS}.json"
    if [[ -f "${METRICS_JSON}" ]]; then
        echo
        echo "----- ${METRICS_JSON} -----"
        cat "${METRICS_JSON}"
    fi
done
