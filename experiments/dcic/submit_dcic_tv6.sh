#!/bin/bash
# Submits the DCIC active-learning grid of al_dcic.sbatch for ONE dataset (default treeversity_6; annotator-distribution
# training): 18 arms x 3 seeds = 54 trajectories. Run from $EUEVAL_WORKDIR (the SLURM logs go to logs/).
#
# Same staging as submit_dcic_full.sh (pig, mice_bone, dcic_synthetic), with a single dataset in the (dataset, seed)
# grid, so N = number of seeds = 3:
#   A1 random (plain r0)          -> B1 remaining 12 plain arms (afterok A1)
#   A2 evidential_eu + ddu_eu     -> B2 evidential_tu           (afterok A2)
#   A3 ensemble_eu  [gpulong]     -> B3 ensemble_tu  [gpulong]  (afterok A3)
# The A stages write the round-0 caches once: all plain arms share prod/shared/<ds>_round0_seed<S>_n<INIT>.pth, the
# native arms share <ds>_native_<family>_round0_seed<S>_n<INIT>.pth, and the ensemble arms share
# <ds>_ens_round0_seed<S>_n<INIT>_m<M>.pth (see al_dcic_experiment.py). Starting B before A finishes would race on
# these files.
#
# Usage (the script submits the jobs):
#   ./submit_dcic_tv6.sh                       # treeversity_6, seeds 1 2 3
#   DATASET=treeversity_1 ./submit_dcic_tv6.sh # another dataset
#   DRY_RUN=1 ./submit_dcic_tv6.sh             # print the sbatch lines, submit nothing
#   SKIP_PREFLIGHT=1 ./submit_dcic_tv6.sh      # skip the optional read-only Python check
#
# Requires bridge/al_dcic.py with "$DATASET" in DATASETS. The optional check bridge/al_dcic_preflight.py is not part
# of the release; the script skips it when the file is absent.
#
# ---------------------------------------------------------------------------
# The '#' in the loader names Treeversity#1 / Treeversity#6 never reaches a shell. This script, --export and
# al_dcic.sbatch carry only the snake_case keys (treeversity_6): the lists are split on spaces, and the output paths,
# the --dataset argument, the oracle-run glob, the dataset YAML path and the regret run names are built from the
# key. al_dcic.dcic_name() reads loader.dcic_name from the YAML (where "Treeversity#6" is quoted, since YAML would
# otherwise read '#' as a comment) and the fork's _build_loader joins it to the data root with pathlib; no shell,
# glob or subprocess is involved. MiceBone image file names also contain '#'
# (e.g. fold1/g#_Mouse20_wt_Leg1_180522_10-49-29#image_0026#00.png) and load through the same path. The only shell
# use of a dcic_name is the quoted data-directory check below, which is never exported.
# ---------------------------------------------------------------------------
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail

DATASET="${DATASET:-${1:-treeversity_6}}"
SEEDS_LIST="${SEEDS_LIST:-1 2 3}"
export INIT="${INIT:-500}" ACQ="${ACQ:-500}" ROUNDS="${ROUNDS:-8}"

# The working directory and the fork checkout default to $EUEVAL_WORKDIR and $EUEVAL_PROBLY_RECORD; the two variables
# below override them, e.g. with DRY_RUN=1 to test the script against a copy.
REB="${REB:-$EUEVAL_WORKDIR}"
ARCHIVE="${ARCHIVE:-$EUEVAL_PROBLY_RECORD}"
SB="$REB/bridge/al_dcic.sbatch"
PY="$ARCHIVE/.venv/bin/python"
DRY_RUN="${DRY_RUN:-0}"

# ----------------------------- preflight ----------------------------------
[[ -f "$SB" ]] || { echo "missing $SB" >&2; exit 1; }
[[ -f "$REB/bridge/al_dcic.py" ]] || { echo "missing bridge/al_dcic.py" >&2; exit 1; }
[[ -f "$ARCHIVE/experiments/epistemic_eval/configs/datasets/${DATASET}.yaml" ]] \
  || { echo "no dataset YAML for ${DATASET}" >&2; exit 1; }

# The argparse of al_dcic_experiment.py rejects any key absent from
# al_dcic.DATASETS; check it here rather than after the array tasks start.
grep -q "\"${DATASET}\"" "$REB/bridge/al_dcic.py" \
  || { echo "bridge/al_dcic.py does not list ${DATASET} in DATASETS -- deploy the patched module first" >&2; exit 1; }

# al_dcic.sbatch fails without a per-seed oracle run; check it here.
for S in $SEEDS_LIST; do
  # shellcheck disable=SC2086
  ORACLES=( "$ARCHIVE"/experiments/epistemic_eval/runs/*_main_oracle_${DATASET}_seed${S} )
  [[ -d "${ORACLES[0]:-/nonexistent}" ]] \
    || { echo "no oracle run *_main_oracle_${DATASET}_seed${S}" >&2; exit 1; }
done

# Data directory: the only place this script uses a dcic_name. It is quoted, so
# the '#' in "Treeversity#6" is an ordinary character; it is never exported.
DCIC_NAME=$(sed -n 's/^ *dcic_name: *"\{0,1\}\([^"]*\)"\{0,1\} *$/\1/p' \
  "$ARCHIVE/experiments/epistemic_eval/configs/datasets/${DATASET}.yaml" | head -1)
[[ -n "$DCIC_NAME" ]] || { echo "could not read loader.dcic_name" >&2; exit 1; }
[[ -d "$ARCHIVE/data/$DCIC_NAME" ]] \
  || { echo "missing data dir $ARCHIVE/data/$DCIC_NAME" >&2; exit 1; }
[[ -f "$ARCHIVE/data/$DCIC_NAME/annotations.json" ]] \
  || { echo "missing $ARCHIVE/data/$DCIC_NAME/annotations.json" >&2; exit 1; }
echo "dataset=${DATASET} dcic_name=${DCIC_NAME} seeds=[${SEEDS_LIST}] budget=${INIT}+${ACQ}x${ROUNDS}"

# Optional read-only check (al_dcic_preflight.py, not in the release; skipped
# when absent): folds, K against the YAML, row sums of p*, and
# pool >= INIT + ACQ*ROUNDS for every seed, which the driver otherwise checks
# only after the venv is built.
if [[ "${SKIP_PREFLIGHT:-0}" != "1" && -f "$REB/bridge/al_dcic_preflight.py" ]]; then
  echo "--- preflight ---"
  PYTHONDONTWRITEBYTECODE=1 SEEDS="$SEEDS_LIST" \
    "$PY" "$REB/bridge/al_dcic_preflight.py" "$DATASET" | tail -25
  echo "--- preflight OK ---"
fi

mkdir -p "$REB/al_dcic" "$REB/logs"

# ------------------------------- grid -------------------------------------
DS_GRID=(); SEED_GRID=()
for s in $SEEDS_LIST; do DS_GRID+=("$DATASET"); SEED_GRID+=("$s"); done
N=${#DS_GRID[@]}   # 3

grid() {  # $@ = arm names; sets STRATS/DATASETS/SEEDS/COUNT
  STRATS=""; DATASETS=""; SEEDS=""; COUNT=0
  for arm in "$@"; do
    for i in $(seq 0 $((N-1))); do
      STRATS+="$arm "; DATASETS+="${DS_GRID[$i]} "; SEEDS+="${SEED_GRID[$i]} "
      COUNT=$((COUNT+1))
    done
  done
}

submit() {  # $1 = label, rest = sbatch args; echoes the job id (or a stub)
  local label="$1"; shift
  if [[ "$DRY_RUN" == "1" ]]; then
    # %q shows the quoting: --export=... is one argument although its value
    # contains spaces (the same form as in submit_dcic_full.sh).
    { printf 'DRY_RUN %s: sbatch' "$label"; printf ' %q' "$@"; printf '\n'; } >&2
    echo "DRYRUN_${label}"
  else
    sbatch --parsable "$@"
  fi
}

# INIT, ACQ and ROUNDS are passed to al_dcic.sbatch through --export.
EXPORTS() { echo "ALL,DATASETS=$DATASETS,STRATS=$STRATS,SEEDS=$SEEDS,INIT=$INIT,ACQ=$ACQ,ROUNDS=$ROUNDS"; }

# --------------------------- stage A (round 0) -----------------------------
grid random
A1=$(submit A1 --array=0-$((COUNT-1)) --export="$(EXPORTS)" "$SB")
echo "A1 random: $A1 ($COUNT tasks, gpu 24h)"

grid evidential_eu ddu_eu
A2=$(submit A2 --array=0-$((COUNT-1)) --export="$(EXPORTS)" "$SB")
echo "A2 native EU: $A2 ($COUNT tasks, gpu 24h)"

# The ensemble arms train M=5 members per round, about five times a plain
# trajectory: the long partition with a 48 h request, as in submit_dcic_full.sh.
grid ensemble_eu
A3=$(submit A3 --array=0-$((COUNT-1)) --partition="$EUEVAL_PARTITION_GPULONG" --time=48:00:00 \
  --export="$(EXPORTS)" "$SB")
echo "A3 ensemble_eu (gpulong): $A3 ($COUNT tasks)"

# --------------------------- stage B (dependent) ---------------------------
grid margin entropy least_confidence dropout_eu dropout_tu dropconnect_eu \
     dropconnect_tu laplace_eu laplace_tu oracle_eu oracle_au oracle_tu
B1=$(submit B1 --array=0-$((COUNT-1)) --dependency=afterok:$A1 \
  --export="$(EXPORTS)" "$SB")
echo "B1 plain arms: $B1 ($COUNT tasks, afterok $A1)"

grid evidential_tu
B2=$(submit B2 --array=0-$((COUNT-1)) --dependency=afterok:$A2 \
  --export="$(EXPORTS)" "$SB")
echo "B2 evidential_tu: $B2 ($COUNT tasks, afterok $A2)"

grid ensemble_tu
B3=$(submit B3 --array=0-$((COUNT-1)) --partition="$EUEVAL_PARTITION_GPULONG" --time=48:00:00 \
  --dependency=afterok:$A3 --export="$(EXPORTS)" "$SB")
echo "B3 ensemble_tu (gpulong): $B3 ($COUNT tasks, afterok $A3)"

if [[ "$DRY_RUN" != "1" ]]; then
  echo "$A1 $A2 $A3 $B1 $B2 $B3" > "$REB/al_dcic/job_ids_${DATASET}.txt"
  echo "ALL SUBMITTED (${DATASET}): $(cat "$REB/al_dcic/job_ids_${DATASET}.txt")"
else
  echo "DRY RUN -- nothing submitted"
fi

# ===========================================================================
# Pool sizes (non-test folds) for seeds 1/2/3 against the budget
# INIT + ACQ*ROUNDS = 4500:
#
#   DATASET=treeversity_1 ./submit_dcic_tv6.sh
#     N=9489  K=6  median 15 votes/img  pools 7577 / 7584 / 7523   OK
#
#   DATASET=turkey ./submit_dcic_tv6.sh
#     N=8040  K=3  median  8 votes/img  pools 6279 / 6368 / 6609   OK
#
#   DATASET=plankton ./submit_dcic_tv6.sh
#     N=12280 K=10  median  7 votes/img  pools 9818 / 9812 / 9823  OK
#
#   benthic does not fit this budget (pools 3912 / 3909 / 3877 < 4500) and is
#   not in al_dcic.DATASETS. It runs with 250 initial labels plus 250 per
#   round for 8 rounds through al_dcic_majority_benthic.py (one label per
#   image) and al_dcic_soft_benthic.py (annotator distribution).
# ===========================================================================
