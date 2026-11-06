#!/bin/bash
#SBATCH --job-name=neurips2026_dcic
#SBATCH --mail-type=ALL
##SBATCH --mail-user=<your e-mail>  # set to receive the job e-mails
#SBATCH --mem=32gb
#SBATCH --output=logs/%x_%A-%a.log
#SBATCH --error=logs/%x_%A-%a.log
##SBATCH --partition=gpufast  # partition used for the paper's runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:1
#SBATCH --array=0-179
#
# DCIC grid: 4 methods x 9 datasets x 5 seeds = 180 array tasks. Every method is refit for every (dataset, seed)
# cell with the method configs configs/methods/<method>.yaml and the dataset configs configs/datasets/<dataset>.yaml.
# The base classifier (used by mc_dropout) is trained with the dataset config's settings: AdamW, lr 3e-4, cosine
# schedule, 100 epochs, early stopping with patience 20 on the validation loss. The methods that train from scratch
# use SGD with the cosine schedule of their method config, overridden by the dataset config's
# training.method_overrides (lr 3e-3, momentum 0.9, weight decay 1e-4, 100 epochs).
#
# Task-id layout:
#     METHOD_IDX  = SLURM_ARRAY_TASK_ID / (9 * 5)        -> 0..3
#     DATASET_IDX = (SLURM_ARRAY_TASK_ID % 45) / 5       -> 0..8
#     SEED        = SLURM_ARRAY_TASK_ID % 5              -> 0..4
#
#     METHODS  = (mc_dropout, evidential, ddu, ensemble)
#     DATASETS = (benthic, mice_bone, pig, plankton, quality_mri,
#                 dcic_synthetic, treeversity_1, treeversity_6, turkey)
# so that
#       0..44   -> mc_dropout x 9 datasets x 5 seeds
#      45..89   -> evidential x 9 datasets x 5 seeds
#      90..134  -> ddu        x 9 datasets x 5 seeds
#     135..179  -> ensemble   x 9 datasets x 5 seeds
#
# Pipeline of one task:
#   (1) prepare_dcic_p_star  -- writes data/<DCICName>/p_star_seed<N>.npz, the annotator distribution p* of the
#                               test fold of this seed (the test fold depends on the seed, see
#                               datasets.dcic.pick_test_fold).
#   (2) compute_oracle       -- writes the oracle run of this (dataset, seed).
#   (3) (mc_dropout only) train the base classifier of this (dataset, seed) if it does not exist.
#   (4) fit_uncertainty -> extract_uncertainties -> compute_decomposition
#                       -> compute_metrics for the losses cross_entropy and zero_one
#
# Tasks of different methods share the outputs of steps (1) and (2) for their (dataset, seed) cell. Both scripts
# skip work whose output exists with a matching hash, so tasks that reach these steps concurrently only repeat a
# few seconds of work.
#
# Environment: EUEVAL_PROBLY_RECORD is the upstream probly checkout with this overlay applied; it holds data/ (the
# DCIC release, one directory per dataset) and experiments/epistemic_eval/runs/. Submit from a directory that
# contains logs/.
#
# Every stage skips work whose cached output carries a matching config-hash sidecar, so a failed task can be rerun
# on its own: sbatch --array=K run_grid_dcic.sh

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
DATASETS=(
    "benthic"
    "mice_bone"
    "pig"
    "plankton"
    "quality_mri"
    "dcic_synthetic"
    "treeversity_1"
    "treeversity_6"
    "turkey"
)
# Directory names of the DCIC release (case-sensitive, with '#'), aligned by index with DATASETS above. The p*
# file of a seed is data/<DCIC_NAMES[i]>/p_star_seed<N>.npz.
DCIC_NAMES=(
    "Benthic"
    "MiceBone"
    "Pig"
    "Plankton"
    "QualityMRI"
    "Synthetic"
    "Treeversity#1"
    "Treeversity#6"
    "Turkey"
)

NUM_DATASETS=${#DATASETS[@]}     # 9
NUM_SEEDS=5
TASKS_PER_METHOD=$(( NUM_DATASETS * NUM_SEEDS ))   # 45

METHOD_IDX=$(( SLURM_ARRAY_TASK_ID / TASKS_PER_METHOD ))
LOCAL_IDX=$(( SLURM_ARRAY_TASK_ID % TASKS_PER_METHOD ))
DATASET_IDX=$(( LOCAL_IDX / NUM_SEEDS ))
SEED=$(( LOCAL_IDX % NUM_SEEDS ))

METHOD="${METHODS[$METHOD_IDX]}"
DATASET_NAME="${DATASETS[$DATASET_IDX]}"
DCIC_NAME="${DCIC_NAMES[$DATASET_IDX]}"

DATASET_CONFIG="experiments/epistemic_eval/configs/datasets/${DATASET_NAME}.yaml"
METHOD_CONFIG="experiments/epistemic_eval/configs/methods/${METHOD}.yaml"

if [[ ! -f "${METHOD_CONFIG}" ]]; then
    echo "ERROR: locked method config not found at ${METHOD_CONFIG}" >&2
    exit 1
fi
if [[ ! -f "${DATASET_CONFIG}" ]]; then
    echo "ERROR: dataset config not found at ${DATASET_CONFIG}" >&2
    exit 1
fi

PY="python"   # the per-task venv is now active.

TODAY="$(date -u +%Y%m%d)"
RUN_ID="${TODAY}_main_${METHOD}_${DATASET_NAME}_seed${SEED}"
RUN_DIR="experiments/epistemic_eval/runs/${RUN_ID}"

# ---------------------------------------------------------------------
# Step (1): annotator distribution p* of this seed's test fold.
#
# The DCIC test fold is the fold at index seed % 5 of the sorted fold names, so p* is computed per seed: different
# seeds have different test images. prepare_dcic_p_star leaves an existing file with identical content untouched.
# ---------------------------------------------------------------------
P_STAR_PATH="data/${DCIC_NAME}/p_star_seed${SEED}.npz"
if [[ ! -f "${P_STAR_PATH}" ]]; then
    echo
    echo "===== prepare_dcic_p_star (dataset=${DATASET_NAME} seed=${SEED}) ====="
    ${PY} -m experiments.epistemic_eval.scripts.prepare_dcic_p_star \
        --dataset-config "${DATASET_CONFIG}" \
        --seed "${SEED}"
fi
if [[ ! -f "${P_STAR_PATH}" ]]; then
    echo "ERROR: p_star sidecar not produced at ${P_STAR_PATH}." >&2
    exit 1
fi

# ---------------------------------------------------------------------
# Step (2): oracle run of this seed.
#
# The CIFAR-10H grid reads one seed-0 oracle run because its test set is the same for every seed. For DCIC the test
# fold changes with the seed, so each (dataset, seed) has its own oracle run, shared by the four methods.
#
# compute_oracle receives the p* file through --p-star-path and the seed through --seed, which names the oracle run
# directory <date>_main_oracle_<dataset>_seed<N>.
# ---------------------------------------------------------------------
shopt -s nullglob
ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_${DATASET_NAME}_seed${SEED})
shopt -u nullglob
if [[ ${#ORACLE_CANDIDATES[@]} -eq 0 ]]; then
    echo
    echo "===== compute_oracle (dataset=${DATASET_NAME} seed=${SEED}) ====="
    ${PY} -m experiments.epistemic_eval.scripts.compute_oracle \
        --dataset-config "${DATASET_CONFIG}" \
        --seed "${SEED}" \
        --p-star-path "${P_STAR_PATH}"
    shopt -s nullglob
    ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_${DATASET_NAME}_seed${SEED})
    shopt -u nullglob
fi
if [[ ${#ORACLE_CANDIDATES[@]} -eq 0 ]]; then
    echo "ERROR: oracle run dir not produced for ${DATASET_NAME} seed=${SEED}." >&2
    exit 1
fi
ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"

# ---------------------------------------------------------------------
# Step (3): base classifier for mc_dropout.
#
# In full-network mode MC-Dropout does not train: fit_uncertainty loads the base classifier of this
# (dataset, seed) and applies probly.method.dropout to it. The base classifier is trained here if no run exists yet.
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
        echo "===== train_classifier (basecls on-demand for ${DATASET_NAME} seed=${SEED}) ====="
        ${PY} -m experiments.epistemic_eval.scripts.train_classifier \
            --config "${DATASET_CONFIG}" \
            --seed "${SEED}"
        shopt -s nullglob
        BASECLS_CANDIDATES=(experiments/epistemic_eval/runs/*_main_basecls_${DATASET_NAME}_seed${SEED}/classifier.pth)
        shopt -u nullglob
    fi
    if [[ ${#BASECLS_CANDIDATES[@]} -eq 0 ]]; then
        echo "ERROR: basecls did not produce classifier.pth for ${DATASET_NAME} seed=${SEED}." >&2
        exit 1
    fi
    CLASSIFIER_PATH="${BASECLS_CANDIDATES[-1]}"
    BASECLS_RUN="$(dirname "${CLASSIFIER_PATH}")"
else
    BASECLS_RUN="(unused; method retrains from scratch)"
    CLASSIFIER_PATH="/dev/null"
fi

echo "============================================================"
echo " run_grid_dcic.sh  (SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID})"
echo "   method:           ${METHOD}"
echo "   dataset:          ${DATASET_NAME}  (DCIC=${DCIC_NAME})"
echo "   seed:             ${SEED}"
echo "   method_config:    ${METHOD_CONFIG}"
echo "   dataset_config:   ${DATASET_CONFIG}"
echo "   p_star:           ${P_STAR_PATH}"
echo "   oracle_run:       ${ORACLE_RUN}"
echo "   basecls_run:      ${BASECLS_RUN}"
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
        --oracle-run "${ORACLE_RUN}" \
        --p-star-path "${P_STAR_PATH}"
done

echo
echo "============================================================"
echo " run_grid_dcic.sh: completed for method=${METHOD} dataset=${DATASET_NAME} seed=${SEED}"
echo "   metrics written under: ${RUN_DIR}"
echo "============================================================"

for LOSS in cross_entropy zero_one; do
    METRICS_JSON="${RUN_DIR}/metrics_${LOSS}.json"
    if [[ -f "${METRICS_JSON}" ]]; then
        echo
        echo "----- ${METRICS_JSON} -----"
        cat "${METRICS_JSON}"
    fi
done
