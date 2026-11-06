#!/bin/bash
#SBATCH --job-name=al_dcic
#SBATCH --mem=64G
#SBATCH --output=logs/al_dcic_%A-%a.log
#SBATCH --error=logs/al_dcic_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#
# One DCIC active-learning trajectory (al_dcic_experiment.py) per array task, then the regret evaluation of the model
# of every round. Array task i runs element i of the space-separated lists DATASETS, STRATS and SEEDS (set by
# submit_dcic_full.sh and submit_dcic_tv6.sh). Budget: INIT (500) initial labels plus ACQ (500) per round for ROUNDS
# (8) rounds; EPOCHS overrides the recipe's 100 epochs. Training targets are the annotator distributions; the DCIC
# recipe is AdamW 3e-4, 100 epochs, early stopping with patience 20 on 10% of the labeled set, 224 px.
# Environment: a uv venv per task (Python 3.13) synced in the epistemic-eval fork ($EUEVAL_PROBLY_RECORD, the working
# directory of the job); laplace-torch 0.2.2.2 and its pinned dependencies only for the laplace arms.
# Outputs: the trajectory under $EUEVAL_WORKDIR/al_dcic/prod and one run directory per round,
# $EUEVAL_WORKDIR/al_dcic/regret/20260726_aldcic_<dataset>_<strategy>_seed<s>_r<r>, evaluated by the fork's
# extract_uncertainties, compute_decomposition and compute_metrics (log and 0/1 loss) against the per-seed oracle run
# *_main_oracle_<dataset>_seed<s>. The plain arms are evaluated through the fork's mc_dropout method on the saved
# checkpoint (loaded, not retrained), the ensemble arms through its ensemble method on the saved members, the native
# arms from the run directories the driver writes. The shared round-0 model is evaluated once, by the random arm
# (run directory 20260726_aldcic_<dataset>_shared_seed<s>_r0).

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR
cd $EUEVAL_PROBLY_RECORD

IFS=' ' read -r -a DS_ARR <<< "${DATASETS}"
IFS=' ' read -r -a STRAT_ARR <<< "${STRATS}"
IFS=' ' read -r -a SEED_ARR <<< "${SEEDS}"
DATASET="${DS_ARR[$SLURM_ARRAY_TASK_ID]}"
STRATEGY="${STRAT_ARR[$SLURM_ARRAY_TASK_ID]}"
SEED="${SEED_ARR[$SLURM_ARRAY_TASK_ID]}"

VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active
if [[ "${STRATEGY}" == laplace* ]]; then
    uv pip install laplace-torch==0.2.2.2 "curvlinops-for-pytorch==2.0.0" "backpack-for-pytorch==1.7.1" "asdfghjkl==0.1a4"
fi

echo "=== al_dcic dataset=${DATASET} strategy=${STRATEGY} seed=${SEED} ==="

INIT="${INIT:-500}"; ACQ="${ACQ:-500}"; ROUNDS="${ROUNDS:-8}"; EPOCHS_ARG="${EPOCHS:+--epochs $EPOCHS}"
OUT="$REB/al_dcic/prod/${DATASET}_${STRATEGY}_seed${SEED}_n${INIT}+${ACQ}x${ROUNDS}"
python "$REB/bridge/al_dcic_experiment.py" \
    --dataset "${DATASET}" --strategy "${STRATEGY}" --seed "${SEED}" \
    --init-size "${INIT}" --acq-size "${ACQ}" --rounds "${ROUNDS}" ${EPOCHS_ARG} \
    --out-root "$REB/al_dcic/prod"

# ---------------- regret evaluation of every checkpoint ----------------
shopt -s nullglob
ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_${DATASET}_seed${SEED})
shopt -u nullglob
if [[ ${#ORACLE_CANDIDATES[@]} -eq 0 ]]; then
    echo "ERROR: no oracle run for ${DATASET} seed${SEED}" >&2; exit 1
fi
ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"
DSCFG="experiments/epistemic_eval/configs/datasets/${DATASET}.yaml"
MCFG_MCD="experiments/epistemic_eval/configs/methods/mc_dropout.yaml"
MCFG_ENS="experiments/epistemic_eval/configs/methods/ensemble.yaml"

eval_stages () {  # $1 = run_dir; assumes method.pth+config.yaml already present OR fit already ran
    local RUN_DIR="$1"
    python -m experiments.epistemic_eval.scripts.extract_uncertainties --run "${RUN_DIR}"
    python -m experiments.epistemic_eval.scripts.compute_decomposition --run "${RUN_DIR}"
    for LOSS in cross_entropy zero_one; do
        python -m experiments.epistemic_eval.scripts.compute_metrics \
            --run "${RUN_DIR}" --loss "${LOSS}" --oracle-run "${ORACLE_RUN}"
    done
}

for R in $(seq 0 "${ROUNDS}"); do
    RUN_DIR="$REB/al_dcic/regret/20260726_aldcic_${DATASET}_${STRATEGY}_seed${SEED}_r${R}"
    if [[ -f "${RUN_DIR}/metrics_zero_one.json" ]]; then
        echo "skip $(basename "${RUN_DIR}") (metrics exist)"; continue
    fi
    if [[ "${STRATEGY}" == evidential_* || "${STRATEGY}" == ddu_* ]]; then
        # native arms: run dir already contains method.pth + config.yaml
        eval_stages "${RUN_DIR}"
    elif [[ "${STRATEGY}" == ensemble* ]]; then
        python -m experiments.epistemic_eval.scripts.fit_uncertainty \
            --method-config "${MCFG_ENS}" \
            --dataset-config "${OUT}/round${R}_ensemble_dataset.yaml" \
            --seed "${SEED}" --run-dir "${RUN_DIR}"
        eval_stages "${RUN_DIR}"
    else
        CK="${OUT}/round${R}_model.pth"
        if [[ "${R}" == "0" ]]; then
            CK="$REB/al_dcic/prod/shared/${DATASET}_round0_seed${SEED}_n${INIT}.pth"
            # round-0 shared: only the random arm evaluates it
            if [[ "${STRATEGY}" != "random" ]]; then continue; fi
            RUN_DIR="$REB/al_dcic/regret/20260726_aldcic_${DATASET}_shared_seed${SEED}_r0"
            if [[ -f "${RUN_DIR}/metrics_zero_one.json" ]]; then continue; fi
        fi
        python -m experiments.epistemic_eval.scripts.fit_uncertainty \
            --method-config "${MCFG_MCD}" --dataset-config "${DSCFG}" \
            --seed "${SEED}" --run-dir "${RUN_DIR}" \
            --classifier-state-dict-path "${CK}"
        eval_stages "${RUN_DIR}"
    fi
done

echo "AL_DCIC ${DATASET} ${STRATEGY} seed${SEED} COMPLETE"
