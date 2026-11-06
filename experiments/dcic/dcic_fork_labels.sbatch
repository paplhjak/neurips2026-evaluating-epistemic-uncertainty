#!/bin/bash
#SBATCH --job-name=dcicfl
##SBATCH --partition=gpu  # partition of the original runs (V100 GPUs); set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=9:00:00
#SBATCH --output=logs/dcicfl_%A-%a.log
#SBATCH --error=logs/dcicfl_%A-%a.log
#
# Retrains the epistemic-eval fork's DCIC methods with one label per image (dcic_fork_labels.py): one task-file line
# "method dataset seed" per array task, method in basecls | ensemble | evidential | ddu.
#   basecls     -> base network, MC-Dropout p=0.1 on it (fit_uncertainty, epochs 0), post-hoc Laplace and DropConnect
#                  p=0.1 on it (dcic_posthoc.py run_cell), then stages, views, compare, check for each of the three
#   ensemble | evidential | ddu -> fit_uncertainty from scratch, then stages, views, compare, check
# Every step skips work that is already complete, so a failed or timed-out task can be resubmitted. A failing run of a
# basecls task does not stop its other runs (the task still ends FAILED). A per-cell lock refuses a second task on the
# same cell. Run on V100 GPUs, like every archived comparator; the 9 h limit covers the longest ensembles (Treeversity,
# about 5.5 h).
# Env: LABELS=hard|soft (required; hard = one label per image, soft = the annotator distribution, a control that
#      reproduces the archived runs), ROOT=<absolute root directly under $EUEVAL_WORKDIR> (required; hard:
#      runs_dcic_labels, soft: runs_dcic_labels_control, either: runs_dcic_labels_smoke, a test root),
#      TASKFILE=<absolute path> (required), TAG (run-name tag, default 20261001),
#      EVAL_WORKERS (8: OOD and post-hoc evaluation loaders only), NUM_WORKERS (empty = archived training value, 0),
#      VERIFY_EVAL_WORKERS=1 (recompute the post-hoc in-distribution samples with 0 workers and require equality),
#      ONLY_FINISH=<method> (rerun the evaluation steps of one existing run of the cell, no training).
# The fork stays read-only: absolute run directories outside it, PYTHONDONTWRITEBYTECODE, GIT_OPTIONAL_LOCKS=0,
# uv sync --frozen --no-install-project into a per-task venv, and on every exit a find -newer check of the fork.
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 NVIDIA_TF32_OVERRIDE=0
# One OpenMP/MKL thread: with 8 threads the per-image ToTensor/Normalize of the num_workers=0 training loader takes
# about 200 ms instead of 3 ms on some nodes. These operations are elementwise, so the values do not depend on the
# thread count; the training math runs on the GPU.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ARCHIVE=$EUEVAL_PROBLY_RECORD
REB=$EUEVAL_WORKDIR
W="$REB/bridge/dcic_fork_labels.py"
TAG="${TAG:-20261001}"
LABELS="${LABELS:?set LABELS=hard (one label per image) or soft (annotator distribution, control)}"
ROOT="${ROOT:?set ROOT=$REB/runs_dcic_labels | $REB/runs_dcic_labels_control | $REB/runs_dcic_labels_smoke}"
TASKFILE="${TASKFILE:?set TASKFILE=<absolute path of the task list>}"
EVAL_WORKERS="${EVAL_WORKERS:-8}"
NUM_WORKERS="${NUM_WORKERS:-}"
VERIFY_EVAL_WORKERS="${VERIFY_EVAL_WORKERS:-0}"

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")
read -r METHOD DS SEED EXTRA_FIELD <<< "$LINE"
[[ -n "${SEED:-}" && -z "${EXTRA_FIELD:-}" ]] || { echo "bad task line $SLURM_ARRAY_TASK_ID in $TASKFILE: '$LINE'" >&2; exit 1; }
case "$METHOD" in basecls|ensemble|evidential|ddu) ;; *) echo "unknown method '$METHOD'" >&2; exit 1 ;; esac
case "$LABELS:$ROOT" in  # the wrapper enforces the same policy
    "hard:$REB/runs_dcic_labels"|"hard:$REB/runs_dcic_labels_smoke") ;;
    "soft:$REB/runs_dcic_labels_control"|"soft:$REB/runs_dcic_labels_smoke") ;;
    *) echo "refusing LABELS=$LABELS with ROOT=$ROOT" >&2; exit 1 ;;
esac
[[ "$TAG" =~ ^[0-9]{8}$ ]] || { echo "TAG must be YYYYMMDD" >&2; exit 1; }

STAMP="$REB/logs/.dcicfl_stamp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"  # same NFS volume as the fork
touch "$STAMP"
VENV_DIR="${SLURM_TMPDIR:-/tmp}/.venv-dcicfl-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
on_exit() {
    local rc=$?
    set +e
    rm -rf "$VENV_DIR"                          # first: a kill during the find below must not leave the venv behind
    local changed
    changed=$(find "$ARCHIVE" \( -path "$ARCHIVE/.venv" -o -path "$ARCHIVE/data/*/fold*" \) -prune \
              -o -newer "$STAMP" -print 2>/dev/null | head -50)
    rm -f "$STAMP"
    if [[ -n "$changed" ]]; then
        echo "ERROR: files under the read-only fork changed during this task (this or a concurrent process):" >&2
        echo "$changed" >&2
        rc=3
    fi
    if [[ $rc -eq 0 ]]; then
        echo "DCIC FORK LABELS $LABELS $METHOD $DS seed$SEED COMPLETE"
    else
        echo "DCIC FORK LABELS $LABELS $METHOD $DS seed$SEED FAILED rc=$rc"
    fi
    exit $rc
}
trap on_exit EXIT
LOCKDIR="$REB/logs/.dcicfl_locks"; mkdir -p "$LOCKDIR"
exec 9>"$LOCKDIR/${TAG}_${LABELS}_$(basename "$ROOT")_${METHOD}_${DS}_seed${SEED}.lock"
flock -n 9 || { echo "another task holds the lock for $METHOD $DS seed$SEED in $ROOT" >&2; exit 1; }

echo "=== dcic_fork_labels labels=$LABELS method=$METHOD dataset=$DS seed=$SEED tag=$TAG root=$ROOT host=$(hostname) ==="
echo "    eval_workers=$EVAL_WORKERS num_workers=${NUM_WORKERS:-archived} verify_eval_workers=$VERIFY_EVAL_WORKERS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

cd "$ARCHIVE"                                   # uv reads the fork's pyproject.toml / uv.lock (read only)
uv venv --python=3.13 "$VENV_DIR"               # per-task environment of the training grid (run_grid_dcic.sh:57-61)
source "$VENV_DIR/bin/activate"
uv sync --active --frozen --no-install-project  # never re-locks uv.lock, never builds probly.egg-info in the fork
export PYTHONPATH="$ARCHIVE/src:$ARCHIVE"
if [[ "$METHOD" == basecls ]]; then              # post-hoc Laplace dependencies, as bridge/dcic_posthoc.sbatch:30
    uv pip install laplace-torch==0.2.2.2 "curvlinops-for-pytorch==2.0.0" "backpack-for-pytorch==1.7.1" "asdfghjkl==0.1a4"
fi
python -c "import sys, torch; assert sys.dont_write_bytecode; print('python', sys.version.split()[0], 'torch', torch.__version__)"

C=(--tag "$TAG" --labels "$LABELS" --root "$ROOT" --dataset "$DS" --seed "$SEED")
NW=(); [[ -n "$NUM_WORKERS" ]] && NW=(--num-workers "$NUM_WORKERS")
VE=(); [[ "$VERIFY_EVAL_WORKERS" == 1 ]] && VE=(--verify-eval-workers)

finish_run() {  # $1: method token of an evaluated run dir; returns non-zero on the first failing step
    python "$W" stages "${C[@]}" --method "$1" || return 1
    python "$W" views "${C[@]}" --method "$1" --eval-workers "$EVAL_WORKERS" || return 1
    python "$W" compare "${C[@]}" --method "$1" || echo "WARNING: compare failed for $1 (informational only)"
    python "$W" check "${C[@]}" --method "$1" || return 1
}

FAIL=0
if [[ -n "${ONLY_FINISH:-}" ]]; then  # rerun the evaluation steps of one existing run of this cell, no training
    finish_run "$ONLY_FINISH" || { echo "ERROR: $ONLY_FINISH $DS seed$SEED failed" >&2; FAIL=1; }
elif [[ "$METHOD" == basecls ]]; then
    python "$W" train "${C[@]}" --method basecls "${NW[@]}"   # everything below needs it: stop here if it fails
    python "$W" check "${C[@]}" --method basecls
    if python "$W" train "${C[@]}" --method mc_dropout; then
        finish_run mc_dropout || { echo "ERROR: mc_dropout $DS seed$SEED failed" >&2; FAIL=1; }
    else
        echo "ERROR: mc_dropout training $DS seed$SEED failed" >&2; FAIL=1
    fi
    if python "$W" posthoc "${C[@]}" --eval-workers "$EVAL_WORKERS" "${VE[@]}"; then
        finish_run laplace || { echo "ERROR: laplace $DS seed$SEED failed" >&2; FAIL=1; }
        finish_run dropconnect || { echo "ERROR: dropconnect $DS seed$SEED failed" >&2; FAIL=1; }
    else
        echo "ERROR: post hoc $DS seed$SEED failed" >&2; FAIL=1
    fi
else
    python "$W" train "${C[@]}" --method "$METHOD" "${NW[@]}"
    finish_run "$METHOD" || FAIL=1
fi
exit "$FAIL"
