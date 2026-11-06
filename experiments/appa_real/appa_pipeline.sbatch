#!/bin/bash
#SBATCH --job-name=appa
##SBATCH --partition=gpu  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/appa_%A-%a.log
# APPA-REAL setup, OOD sets and the fork-of-record's own method stages. Runs the fork's stage scripts, unchanged, from a
# clone of $EUEVAL_PROBLY_RECORD at commit 3abe49c4 in $A/fork (A = $EUEVAL_WORKDIR/appa); data, weights, features, p*
# and runs live under $A, never in the checkout, and a task fails if a file under the checkout changes while it runs.
#   STAGE=setup    (one task): clone, shared venv $A/venv (Python 3.13, the checkout's uv.lock, plus laplace-torch and
#                  its pinned dependencies), copy of the APPA-REAL release, backbone features of train/valid/test
#                  ($A/feat), p* of the three splits ($A/pstar), oracle run (seed 0; the APPA-REAL test split is fixed).
#   STAGE=oodprep  OOD image sets and their backbone features (appa_ood_prep.py; sets OOD_SETS, list LAION_FILTER).
#   STAGE=fit      (array over TASKFILE lines "<method> <seed>"): the fork-of-record's five method modules (mc_dropout,
#                  ensemble, evidential, ddu, laplace): fit_uncertainty, extract_uncertainties, compute_decomposition
#                  (one call covers both losses) into $A/runs/${TAG}_main_<method>_appa_real_seed<seed>.
#   STAGE=ood, al  OOD scores (appa_ood.py) and active learning (appa_al.py, not in this directory) of the STAGE=fit runs.
# The fifteen-method runs and their active learning use appa_bench2*.sbatch and appa_al2.sbatch instead of fit, ood, al.
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4   # fixed thread count: mc_dropout and Laplace train on the CPU
ARCHIVE=$EUEVAL_PROBLY_RECORD
REB=$EUEVAL_WORKDIR
A=$REB/appa
CLONE=$A/fork
CFG=$A/cfg/appa_real.yaml
VENV=$A/venv
COMMIT=3abe49c4aaa3c081a29e1b6e9c981bebedfcb00b
APPA_SRC=$EUEVAL_APPA_REAL_SRC
TAG="${TAG:-20261005}"
STAGE="${STAGE:?set STAGE=setup|fit}"
[[ "$TAG" =~ ^[0-9]{8}$ ]] || { echo "TAG must be YYYYMMDD" >&2; exit 1; }

STAMP="$REB/logs/.appa_stamp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
touch "$STAMP"
on_exit() {
    local rc=$? changed
    set +e
    changed=$(find "$ARCHIVE" \( -path "$ARCHIVE/.venv" -o -path "$ARCHIVE/data/*/fold*" \) -prune \
              -o -newer "$STAMP" -print 2>/dev/null | head -50)
    rm -f "$STAMP"
    if [[ -n "$changed" ]]; then
        echo "ERROR: files under the read-only archive changed during this task:" >&2; echo "$changed" >&2; rc=3
    fi
    echo "APPA $STAGE ${METHOD:-} ${SEED:-} $([[ $rc -eq 0 ]] && echo COMPLETE || echo "FAILED rc=$rc")"
    exit $rc
}
trap on_exit EXIT
echo "=== appa stage=$STAGE tag=$TAG host=$(hostname) ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

py() { (cd "$CLONE" && python -m "experiments.epistemic_eval.scripts.$1" "${@:2}"); }

if [[ "$STAGE" == setup ]]; then
    exec 9>"$A/.setup.lock"; flock -n 9 || { echo "another setup task is running" >&2; exit 1; }
    if [[ ! -d "$CLONE/.git" ]]; then
        git clone --no-hardlinks --quiet "$ARCHIVE" "$CLONE"
    fi
    [[ "$(git -C "$CLONE" rev-parse HEAD)" == "$COMMIT" ]] || { echo "clone is not at $COMMIT" >&2; exit 1; }
    cp "$ARCHIVE/uv.lock" "$CLONE/uv.lock"
    dirty=$(git -C "$CLONE" status --porcelain --untracked-files=no | grep -v ' uv.lock$' || true)
    [[ -z "$dirty" ]] || { echo "clone has local changes: $dirty" >&2; exit 1; }
    if [[ ! -f "$A/data/appa-real-release/gt_test.csv" ]]; then
        mkdir -p "$A/data"; cp -a "$APPA_SRC" "$A/data/"
    fi
    for s in train valid test; do
        n=$(ls "$A/data/appa-real-release/$s" | grep -c '_face.jpg$')
        echo "face crops $s: $n"
    done
    if [[ ! -x "$VENV/bin/python" ]]; then
        uv venv --python=3.13 "$VENV"
    fi
    source "$VENV/bin/activate"
    (cd "$CLONE" && uv sync --active --frozen --no-install-project)
    uv pip install laplace-torch==0.2.2.2 "curvlinops-for-pytorch==2.0.0" "backpack-for-pytorch==1.7.1" "asdfghjkl==0.1a4"
    export PYTHONPATH="$CLONE/src:$CLONE"
    python -c "import sys, torch, probly, laplace; print('python', sys.version.split()[0], 'torch', torch.__version__, 'probly', probly.__file__)"
    py extract_features --config "$CFG" --cache-dir "$A/feat"
    mkdir -p "$A/pstar"
    for s in train valid test; do
        py prepare_appa_real_p_star --root "$A/data/appa-real-release" --split "$s" --output-path "$A/pstar/p_star_$s.npz"
    done
    mkdir -p "$A/runs"
    py compute_oracle --dataset-config "$CFG" --p-star-path "$A/pstar/p_star_test.npz" --output-root "$A/runs" --seed 0
    exit 0
fi

if [[ "$STAGE" == fit ]]; then
    TASKFILE="${TASKFILE:?set TASKFILE}"
    read -r METHOD SEED EXTRA <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")"
    [[ -n "${SEED:-}" && -z "${EXTRA:-}" ]] || { echo "bad task line $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
    case "$METHOD" in mc_dropout|ensemble|evidential|ddu|laplace) ;; *) echo "unknown method $METHOD" >&2; exit 1 ;; esac
    RUN="$A/runs/${TAG}_main_${METHOD}_appa_real_seed${SEED}"
    exec 9>"$A/.${TAG}_${METHOD}_${SEED}.lock"; flock -n 9 || { echo "lock held for $METHOD $SEED" >&2; exit 1; }
    source "$VENV/bin/activate"
    export PYTHONPATH="$CLONE/src:$CLONE"
    py fit_uncertainty --method-config "$CLONE/experiments/epistemic_eval/configs/methods/$METHOD.yaml" \
        --dataset-config "$CFG" --seed "$SEED" --run-dir "$RUN" --feature-cache-dir "$A/feat"
    py extract_uncertainties --run "$RUN" --feature-cache-dir "$A/feat"
    py compute_decomposition --run "$RUN"
    exit 0
fi
if [[ "$STAGE" == oodprep || "$STAGE" == ood ]]; then
    source "$VENV/bin/activate"
    export PYTHONPATH="$CLONE/src:$CLONE"
    cd "$CLONE"
    if [[ "$STAGE" == oodprep ]]; then   # OOD image sets (OOD_SETS) and their backbone features
        python "$REB/bridge/appa_ood_prep.py" --dataset-config "$CFG" --out "$A/ood" --feat "$A/feat_ood" --n 2000 --seed 0 \
            --sets ${OOD_SETS:-morph imagenet224 places365} --laion-filter "${LAION_FILTER:-$A/ood/laion_filter/laion_ood_faces.csv}"
    else                                  # score both sets with every run of tag $TAG; RUNS_GLOB narrows the set
        python "$REB/bridge/appa_ood.py" --runs $A/runs/${RUNS_GLOB:-${TAG}_main_*_appa_real_seed*} \
            --id-feat "$A/feat" --ood-feat $(for s in ${OOD_SETS:-morph imagenet224 places365 imagenet}; do echo "$A/feat_ood/$s"; done) \
            --scratch "$A/ood_scratch_${SLURM_JOB_ID}" --out "$A/ood_results"
    fi
    exit 0
fi
if [[ "$STAGE" == al ]]; then           # array over TASKFILE lines "<method> <seed>"; ARMS/N0/BATCH/ROUNDS optional
    TASKFILE="${TASKFILE:?set TASKFILE}"
    read -r METHOD SEED EXTRA <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")"
    [[ -n "${SEED:-}" && -z "${EXTRA:-}" ]] || { echo "bad task line $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
    exec 9>"$A/.al_${AL_OUT:-al}_${METHOD}_${SEED}.lock"; flock -n 9 || { echo "lock held" >&2; exit 1; }
    source "$VENV/bin/activate"
    export PYTHONPATH="$CLONE/src:$CLONE"
    cd "$CLONE"
    ORACLE=$(ls -d "$A"/runs/*_main_oracle_appa_real_seed0 | tail -1)
    python "$REB/bridge/appa_al.py" --method "$METHOD" --seed "$SEED" ${ARMS:+--arms $ARMS} \
        --n0 "${N0:-100}" --batch "${BATCH:-100}" --rounds "${ROUNDS:-10}" --dataset-config "$CFG" \
        --methods-dir "$CLONE/experiments/epistemic_eval/configs/methods" --feat "$A/feat" --oracle-run "$ORACLE" \
        --out "$A/${AL_OUT:-al}"
    exit 0
fi
echo "unknown STAGE $STAGE" >&2; exit 1
