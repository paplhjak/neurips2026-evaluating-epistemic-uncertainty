#!/bin/bash
# Submits the DCIC active-learning grid of al_dcic.sbatch on pig, mice_bone and dcic_synthetic (annotator-distribution
# training): 18 arms x 3 seeds x 3 datasets = 162 trajectories. Run from $EUEVAL_WORKDIR (the SLURM logs go to logs/).
# The submission is staged so that each round-0 cache is written by one job only:
#   A1 random (plain r0)          -> B1 remaining 12 plain arms (afterok A1)
#   A2 evidential_eu + ddu_eu     -> B2 evidential_tu           (afterok A2)
#   A3 ensemble_eu  [gpulong]     -> B3 ensemble_tu  [gpulong]  (afterok A3)
# The ensemble stages run on $EUEVAL_PARTITION_GPULONG with a 48 h limit (M=5 members are trained per round). The six
# job ids are written to $EUEVAL_WORKDIR/al_dcic/job_ids.txt.
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
SB=$EUEVAL_WORKDIR/bridge/al_dcic.sbatch

DS_GRID=(); SEED_GRID=()
for ds in pig mice_bone dcic_synthetic; do
  for s in 1 2 3; do DS_GRID+=("$ds"); SEED_GRID+=("$s"); done
done
N=${#DS_GRID[@]}   # 9

grid() {  # $@ = arm names; sets STRATS/DATASETS/SEEDS/COUNT
  STRATS=""; DATASETS=""; SEEDS=""; COUNT=0
  for arm in "$@"; do
    for i in $(seq 0 $((N-1))); do
      STRATS+="$arm "; DATASETS+="${DS_GRID[$i]} "; SEEDS+="${SEED_GRID[$i]} "
      COUNT=$((COUNT+1))
    done
  done
}

grid random
A1=$(sbatch --parsable --array=0-$((COUNT-1)) \
  --export=ALL,DATASETS="$DATASETS",STRATS="$STRATS",SEEDS="$SEEDS" "$SB")
echo "A1 random: $A1 ($COUNT tasks)"

grid evidential_eu ddu_eu
A2=$(sbatch --parsable --array=0-$((COUNT-1)) \
  --export=ALL,DATASETS="$DATASETS",STRATS="$STRATS",SEEDS="$SEEDS" "$SB")
echo "A2 native EU: $A2 ($COUNT tasks)"

grid ensemble_eu
A3=$(sbatch --parsable --array=0-$((COUNT-1)) --partition="$EUEVAL_PARTITION_GPULONG" --time=48:00:00 \
  --export=ALL,DATASETS="$DATASETS",STRATS="$STRATS",SEEDS="$SEEDS" "$SB")
echo "A3 ensemble_eu (gpulong): $A3 ($COUNT tasks)"

grid margin entropy least_confidence dropout_eu dropout_tu dropconnect_eu dropconnect_tu laplace_eu laplace_tu oracle_eu oracle_au oracle_tu
B1=$(sbatch --parsable --array=0-$((COUNT-1)) --dependency=afterok:$A1 \
  --export=ALL,DATASETS="$DATASETS",STRATS="$STRATS",SEEDS="$SEEDS" "$SB")
echo "B1 plain arms: $B1 ($COUNT tasks, afterok $A1)"

grid evidential_tu
B2=$(sbatch --parsable --array=0-$((COUNT-1)) --dependency=afterok:$A2 \
  --export=ALL,DATASETS="$DATASETS",STRATS="$STRATS",SEEDS="$SEEDS" "$SB")
echo "B2 evidential_tu: $B2 ($COUNT tasks, afterok $A2)"

grid ensemble_tu
B3=$(sbatch --parsable --array=0-$((COUNT-1)) --partition="$EUEVAL_PARTITION_GPULONG" --time=48:00:00 --dependency=afterok:$A3 \
  --export=ALL,DATASETS="$DATASETS",STRATS="$STRATS",SEEDS="$SEEDS" "$SB")
echo "B3 ensemble_tu (gpulong): $B3 ($COUNT tasks, afterok $A3)"

echo "$A1 $A2 $A3 $B1 $B2 $B3" > $EUEVAL_WORKDIR/al_dcic/job_ids.txt
echo "ALL SUBMITTED: $(cat $EUEVAL_WORKDIR/al_dcic/job_ids.txt)"
