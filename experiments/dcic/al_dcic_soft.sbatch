#!/bin/bash
#SBATCH --job-name=aldcicsoft
#SBATCH --mem=64G
#SBATCH --output=logs/aldcicsoft_%A-%a.log
##SBATCH --partition=gpu  # set SBATCH_PARTITION or pass --partition (experiments/README.md)
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
# DCIC active learning of the own-code arms on the annotator distribution: al_dcic.sbatch's protocol in the layout of
# al_dcic_majority.sbatch. al_dcic_experiment.py runs without the one-label wrapper (vote histograms as targets; budget
# 500 + 500 x 8 rounds); Benthic runs through al_dcic_soft_benthic.py with INIT=ACQ=250. Outputs under $ROOT/{prod,regret}
# (default $EUEVAL_WORKDIR/al_dcic_soft; common/al_dcic_collect_curves.py reads $EUEVAL_SCRATCH/neurips2026_al/al_dcic_soft,
# because the per-round checkpoints take 1.2-1.8 GiB per arm), regret tag 20261021_aldcicsoft. Round 0 of the plain
# arms is shared: run 'random' with ROUNDS=0 first. Task lines of TASKFILE: "<dataset> <strategy> <seed>".
# Environment: TASKFILE (required), ROOT, INIT, ACQ, ROUNDS, EPOCHS. The regret evaluation of every round's checkpoint
# runs the stage scripts of the epistemic-eval fork (log and 0/1 loss; the Brier loss comes from the views stage).
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
REB=$EUEVAL_WORKDIR
ARCHIVE=$EUEVAL_PROBLY_RECORD
ROOT="${ROOT:-$REB/al_dcic_soft}"
TASKFILE="${TASKFILE:?set TASKFILE}"
read -r DATASET STRATEGY SEED EXTRA <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")"
[[ -n "${SEED:-}" && -z "${EXTRA:-}" ]] || { echo "bad task line $SLURM_ARRAY_TASK_ID in $TASKFILE" >&2; exit 1; }
INIT="${INIT:-500}"; ACQ="${ACQ:-500}"; ROUNDS="${ROUNDS:-8}"; EPOCHS_ARG="${EPOCHS:+--epochs $EPOCHS}"
mkdir -p "$ROOT/prod" "$ROOT/regret" "$ROOT/locks"
exec 9>"$ROOT/locks/${DATASET}_${STRATEGY}_seed${SEED}.lock"; flock -n 9 || { echo "lock held" >&2; exit 1; }

STAMP="$REB/logs/.aldcicmaj_stamp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"; touch "$STAMP"
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-aldcicmaj-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
on_exit() {
    local rc=$?; set +e
    rm -rf "$VENV_DIR"
    local changed; changed=$(find "$ARCHIVE" \( -path "$ARCHIVE/.venv" -o -path "$ARCHIVE/data/*/fold*" \) -prune -o -newer "$STAMP" -print 2>/dev/null | head -20)
    rm -f "$STAMP"
    [[ -z "$changed" ]] || { echo "ERROR: files under the read-only fork changed during this task:" >&2; echo "$changed" >&2; rc=3; }
    echo "AL_DCIC_MAJORITY ${DATASET} ${STRATEGY} seed${SEED} $([[ $rc -eq 0 ]] && echo COMPLETE || echo "FAILED rc=$rc")"
    exit $rc
}
trap on_exit EXIT

cd "$ARCHIVE"
uv venv --python=3.13 "$VENV_DIR"
source "$VENV_DIR/bin/activate"
uv sync --active --frozen --no-install-project
if [[ "${STRATEGY}" == laplace* ]]; then
    uv pip install laplace-torch==0.2.2.2 "curvlinops-for-pytorch==2.0.0" "backpack-for-pytorch==1.7.1" "asdfghjkl==0.1a4"
fi
export PYTHONPATH="$ARCHIVE/src:$ARCHIVE"
echo "=== al_dcic SOFT (annotator distributions) dataset=${DATASET} strategy=${STRATEGY} seed=${SEED} init=${INIT} acq=${ACQ} rounds=${ROUNDS} ${EPOCHS_ARG} host=$(hostname) ==="

OUT="$ROOT/prod/${DATASET}_${STRATEGY}_seed${SEED}_n${INIT}+${ACQ}x${ROUNDS}"
DRIVER="$REB/bridge/al_dcic_experiment.py"
[[ "$DATASET" == benthic ]] && DRIVER="$REB/bridge/al_dcic_soft_benthic.py"
python "$DRIVER" \
    --dataset "${DATASET}" --strategy "${STRATEGY}" --seed "${SEED}" \
    --init-size "${INIT}" --acq-size "${ACQ}" --rounds "${ROUNDS}" ${EPOCHS_ARG} \
    --out-root "$ROOT/prod"

# ---------------- regret evaluation of every round's checkpoint (as in al_dcic.sbatch) ----------------
shopt -s nullglob; ORACLE_CANDIDATES=(experiments/epistemic_eval/runs/*_main_oracle_${DATASET}_seed${SEED}); shopt -u nullglob
[[ ${#ORACLE_CANDIDATES[@]} -gt 0 ]] || { echo "ERROR: no oracle run for ${DATASET} seed${SEED}" >&2; exit 1; }
ORACLE_RUN="${ORACLE_CANDIDATES[-1]}"
DSCFG="experiments/epistemic_eval/configs/datasets/${DATASET}.yaml"
MCFG_MCD="experiments/epistemic_eval/configs/methods/mc_dropout.yaml"
MCFG_ENS="experiments/epistemic_eval/configs/methods/ensemble.yaml"
eval_stages () {
    local RUN_DIR="$1"
    python -m experiments.epistemic_eval.scripts.extract_uncertainties --run "${RUN_DIR}"
    python -m experiments.epistemic_eval.scripts.compute_decomposition --run "${RUN_DIR}"
    for LOSS in cross_entropy zero_one; do   # Brier comes from the views stage (bridge/brier.py), not the fork
        python -m experiments.epistemic_eval.scripts.compute_metrics --run "${RUN_DIR}" --loss "${LOSS}" --oracle-run "${ORACLE_RUN}"
    done
}
for R in $(seq 0 "${ROUNDS}"); do
    RUN_DIR="$ROOT/regret/20261021_aldcicsoft_${DATASET}_${STRATEGY}_seed${SEED}_r${R}"
    if [[ -f "${RUN_DIR}/metrics_zero_one.json" ]]; then echo "skip $(basename "${RUN_DIR}") (metrics exist)"; continue; fi
    if [[ "${STRATEGY}" == evidential_* || "${STRATEGY}" == ddu_* ]]; then
        SRC="$ROOT/regret/20260726_aldcic_${DATASET}_${STRATEGY}_seed${SEED}_r${R}"   # the driver's frozen REGRET_TAG
        [[ -d "$SRC" ]] || { echo "ERROR: native run dir $SRC missing" >&2; exit 1; }
        [[ "$SRC" == "$RUN_DIR" ]] || { mkdir -p "$RUN_DIR"; cp -a "$SRC/." "$RUN_DIR/"; }
        eval_stages "${RUN_DIR}"
    elif [[ "${STRATEGY}" == ensemble* ]]; then
        python -m experiments.epistemic_eval.scripts.fit_uncertainty --method-config "${MCFG_ENS}" \
            --dataset-config "${OUT}/round${R}_ensemble_dataset.yaml" --seed "${SEED}" --run-dir "${RUN_DIR}"
        eval_stages "${RUN_DIR}"
    else
        CK="${OUT}/round${R}_model.pth"
        if [[ "${R}" == "0" ]]; then
            CK="$ROOT/prod/shared/${DATASET}_round0_seed${SEED}_n${INIT}.pth"
            if [[ "${STRATEGY}" != "random" ]]; then continue; fi
            RUN_DIR="$ROOT/regret/20261021_aldcicsoft_${DATASET}_shared_seed${SEED}_r0"
            [[ -f "${RUN_DIR}/metrics_zero_one.json" ]] && continue
        fi
        python -m experiments.epistemic_eval.scripts.fit_uncertainty --method-config "${MCFG_MCD}" --dataset-config "${DSCFG}" \
            --seed "${SEED}" --run-dir "${RUN_DIR}" --classifier-state-dict-path "${CK}"
        eval_stages "${RUN_DIR}"
    fi
done
