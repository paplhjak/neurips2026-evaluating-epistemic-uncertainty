#!/bin/bash
#SBATCH --job-name=al_traj
#SBATCH --mem=64G
#SBATCH --output=logs/al_traj_%A-%a.log
#SBATCH --error=logs/al_traj_%A-%a.log
##SBATCH --partition=gpu  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#
# Active-learning trajectory of one own-code arm (al_experiment.py) and the regret evaluation of every checkpoint on
# CIFAR-10H in the same job. Task mapping via the STRATS, SEEDS and EVAL_R0S environment lists (parallel arrays, one
# entry per array task), set by submit_au_wave.sh, submit_loss_wave.sh or on the sbatch command line. One GPU type
# (V100) for all active-learning jobs.
# Protocol: 1,000 initial labels + 1,000 x 9 rounds -> 10,000 labels, 200-epoch retrains from scratch (the CIFAR-10
# recipe), scoring of the full pool.
#
# Regret evaluation: every checkpoint is evaluated by the same fixed evaluator, the fork's mc_dropout method (p = 0.1
# inserted, S = 20), so the regret differences between strategies reflect the acquired data only. Ensemble strategies
# are the exception: their checkpoints are 5-member ensembles, evaluated with the fork's ensemble method through
# ensemble_classifier_paths. The shared round-0 model is evaluated only by the task with EVAL_R0=1.

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
REB=$EUEVAL_WORKDIR
cd $EUEVAL_PROBLY_RECORD

IFS=' ' read -r -a STRAT_ARR <<< "${STRATS}"
IFS=' ' read -r -a SEED_ARR <<< "${SEEDS}"
IFS=' ' read -r -a R0_ARR <<< "${EVAL_R0S}"
STRATEGY="${STRAT_ARR[$SLURM_ARRAY_TASK_ID]}"
SEED="${SEED_ARR[$SLURM_ARRAY_TASK_ID]}"
EVAL_R0="${R0_ARR[$SLURM_ARRAY_TASK_ID]}"

VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
trap 'rm -rf "$VENV_DIR"' EXIT
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active
if [[ "${STRATEGY}" == laplace* ]]; then
    uv pip install laplace-torch==0.2.2.2 "curvlinops-for-pytorch==2.0.0" "backpack-for-pytorch==1.7.1" "asdfghjkl==0.1a4"
fi

echo "=== al_traj strategy=${STRATEGY} seed=${SEED} eval_r0=${EVAL_R0} ==="

OUT="$REB/al/prod/${STRATEGY}_seed${SEED}_n1000+1000x9_e200"
python "$REB/bridge/al_experiment.py" \
    --strategy "${STRATEGY}" --seed "${SEED}" \
    --init-size 1000 --acq-size 1000 --rounds 9 --epochs 200 \
    --out-root "$REB/al/prod"

# ---------------- regret evaluation of every checkpoint ----------------
ORACLE_RUN="$EUEVAL_PROBLY_RECORD/experiments/epistemic_eval/runs/20260505_main_oracle_cifar10h_seed0"
DSCFG="experiments/epistemic_eval/configs/datasets/cifar10h.yaml"
MCFG_MCD="experiments/epistemic_eval/configs/methods/mc_dropout.yaml"
MCFG_ENS="experiments/epistemic_eval/configs/methods/ensemble.yaml"

eval_ckpt () {  # $1 = run_dir, $2 = classifier ckpt ('' for ensemble), $3 = dataset cfg, $4 = method cfg
    local RUN_DIR="$1" CK="$2" DCF="$3" MCF="$4"
    if [[ -f "${RUN_DIR}/metrics_zero_one.json" ]]; then
        echo "skip $(basename "${RUN_DIR}") (metrics exist)"; return 0
    fi
    if [[ -n "${CK}" ]]; then
        python -m experiments.epistemic_eval.scripts.fit_uncertainty \
            --method-config "${MCF}" --dataset-config "${DCF}" --seed "${SEED}" \
            --run-dir "${RUN_DIR}" --classifier-state-dict-path "${CK}"
    else
        python -m experiments.epistemic_eval.scripts.fit_uncertainty \
            --method-config "${MCF}" --dataset-config "${DCF}" --seed "${SEED}" \
            --run-dir "${RUN_DIR}"
    fi
    python -m experiments.epistemic_eval.scripts.extract_uncertainties --run "${RUN_DIR}"
    python -m experiments.epistemic_eval.scripts.compute_decomposition --run "${RUN_DIR}"
    for LOSS in cross_entropy zero_one; do
        python -m experiments.epistemic_eval.scripts.compute_metrics \
            --run "${RUN_DIR}" --loss "${LOSS}" --oracle-run "${ORACLE_RUN}"
    done
}

if [[ "${STRATEGY}" == evidential_* || "${STRATEGY}" == ddu_* ]]; then
    # Native arms: run dirs already contain method.pth + config.yaml
    # (written by al_native.save_native_run); only the eval stages run.
    for R in $(seq 0 9); do
        RUN_DIR="$REB/al/regret/20260725_al_${STRATEGY}_seed${SEED}_r${R}"
        if [[ -f "${RUN_DIR}/metrics_zero_one.json" ]]; then
            echo "skip $(basename "${RUN_DIR}") (metrics exist)"; continue
        fi
        python -m experiments.epistemic_eval.scripts.extract_uncertainties --run "${RUN_DIR}"
        python -m experiments.epistemic_eval.scripts.compute_decomposition --run "${RUN_DIR}"
        for LOSS in cross_entropy zero_one; do
            python -m experiments.epistemic_eval.scripts.compute_metrics \
                --run "${RUN_DIR}" --loss "${LOSS}" --oracle-run "${ORACLE_RUN}"
        done
    done
elif [[ "${STRATEGY}" == ensemble* ]]; then
    for R in $(seq 0 9); do
        eval_ckpt "$REB/al/regret/20260725_al_${STRATEGY}_seed${SEED}_r${R}" "" \
                  "${OUT}/round${R}_ensemble_dataset.yaml" "${MCFG_ENS}"
    done
else
    if [[ "${EVAL_R0}" == "1" ]]; then
        eval_ckpt "$REB/al/regret/20260725_al_shared_seed${SEED}_r0" \
                  "$REB/al/prod/shared/round0_seed${SEED}_n1000_e200.pth" \
                  "${DSCFG}" "${MCFG_MCD}"
    fi
    for R in $(seq 1 9); do
        eval_ckpt "$REB/al/regret/20260725_al_${STRATEGY}_seed${SEED}_r${R}" \
                  "${OUT}/round${R}_model.pth" "${DSCFG}" "${MCFG_MCD}"
    done
fi

echo "AL TRAJ ${STRATEGY} seed${SEED} COMPLETE"
