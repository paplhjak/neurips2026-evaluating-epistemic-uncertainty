#!/bin/bash
#SBATCH --job-name=appabench2md
##SBATCH --partition=cpufast  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=logs/appabench2md_%A-%a.log
# APPA-REAL with one label per image (bridge/appa_bench2_single.py, tag 20261021md): training and validation targets are
# the one-hot lower median of the votes; otherwise as appa_bench2.sbatch. Array over TASKFILE lines "<label> <seed>";
# CPU only. Stage 1: upstream probly 9b35ae48 for every method, the fork checkout ($EUEVAL_PROBLY_FORK, commit and clean
# tree checked) for SubEnsemble with MLP heads. Stage 2, the fork-of-record env (appa/venv, clone appa/fork at
# 3abe49c4): bridge/appa_bench_ood.py (decompositions, OOD AUROCs) -> appa/ood_results/<run>.json.
# SMOKE=1: short test configuration (at most 3 epochs, 5 Laplace grid values, run-dir suffix __smoke, OOD results to
# appa/ood_results_smoke).
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 WANDB_MODE=disabled
export WANDB_DIR=$EUEVAL_SCRATCH/neurips2026_scratch/wandb
REB=$EUEVAL_WORKDIR
A=$REB/appa
V=$EUEVAL_PROBLY_UPSTREAM
FK=$EUEVAL_PROBLY_FORK
CLONE=$A/fork
TAG="${TAG:-20261021md}"
TASKFILE="${TASKFILE:?set TASKFILE}"
read -r LABEL SEED EXTRA <<< "$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKFILE")"
[[ -n "${SEED:-}" && -z "${EXTRA:-}" ]] || { echo "bad task line $SLURM_ARRAY_TASK_ID" >&2; exit 1; }
[[ "$(git -C "$V" rev-parse HEAD)" == 9b35ae488160979a0a3264fa82354ad7379b1f74 ]] || { echo "vendor clone moved" >&2; exit 1; }
[[ "$(git -C "$FK" rev-parse --short=8 HEAD)" == 55007c6c ]] || { echo "fork clone moved" >&2; exit 1; }
[[ -z "$(git -C "$FK" status --porcelain --untracked-files=no)" ]] || { echo "fork clone modified" >&2; exit 1; }
SFX=""; FLAGS=""; OUT=$A/ood_results
if [[ "${SMOKE:-0}" == 1 ]]; then SFX="__smoke"; FLAGS="--suffix __smoke --max-epochs 3 --laplace-grid 5"; OUT=$A/ood_results_smoke; fi
RUN="$A/runs/${TAG}_main_${LABEL}_appa_real_seed${SEED}${SFX}"
echo "=== appa_bench2 $LABEL $SEED tag=$TAG host=$(hostname) $(date -Is) ==="
exec 9>"$A/.bench2_${TAG}_${LABEL}_${SEED}${SFX}.lock"; flock -n 9 || { echo "lock held" >&2; exit 1; }
mkdir -p "$WANDB_DIR"
T0=$(date +%s)
SRC="$V/src"; APPA_FORK=0
[[ "$LABEL" == subensemble ]] && { SRC="$FK/src"; APPA_FORK=1; }
APPA_FORK=$APPA_FORK PYTHONPATH="$SRC" "$V/.venv/bin/python" "$REB/bridge/appa_bench2_single.py" --label "$LABEL" --seed "$SEED" --tag "$TAG" $FLAGS
T1=$(date +%s)
source "$A/venv/bin/activate"
export PYTHONPATH="$CLONE/src:$CLONE"
(cd "$CLONE" && python "$REB/bridge/appa_bench_ood.py" --runs "$RUN" --ood-pred "$A/ood_pred_${TAG}" --out "$OUT")
T2=$(date +%s)
echo "APPA_BENCH2 $LABEL $SEED COMPLETE fit_stage_s=$((T1 - T0)) score_stage_s=$((T2 - T1))"
