#!/bin/bash
# Submit the benchmark-native CIFAR-10 active-learning arms (methods x {eu, tu} x seeds 1-3).
#
# Each group: a round-0 array (ROUNDS=0; trains and caches the shared round-0 model per (method, seed)), followed by
# the EU and TU trajectory arrays chained with aftercorr (array task i waits for round-0 task i).
#   group A (sngp, het_net, bayesian, postnet, natpn, mc_dropout_p05, dropconnect_p05) -> $EUEVAL_PARTITION_GPU (24 h)
#   group B (batchensemble, subensemble)                                             -> $EUEVAL_PARTITION_GPULONG (72 h)
#   group S (swag, driver al_swag.py)                                                -> $EUEVAL_PARTITION_GPU (24 h)
# V100 partitions only, as for the other active-learning jobs.
#
# Usage: submit_al_bench.sh [A|B|S|any combination]   (default AB). Appends the job ids to al/job_ids_albench.txt.
# Environment: THROTTLE_R0, THROTTLE_A, THROTTLE_B (array %N), NICE, AFTER (a dependency of the round-0 arrays).
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
REB=$EUEVAL_WORKDIR
cd "$REB"
GRP="${1:-AB}"
SEEDS_LIST=(1 2 3)

# Concurrency throttles (array %N) and a nice value keep the footprint at about 2 concurrent trajectories plus short
# round-0 jobs, inside the per-user GPU limits of the cluster.
THROTTLE_R0="${THROTTLE_R0:-2}"
THROTTLE_A="${THROTTLE_A:-1}"   # per EU / TU array on gpu  -> 2 trajectories at once
THROTTLE_B="${THROTTLE_B:-1}"   # per EU / TU array on gpulong -> 2 at once
NICE="${NICE:-500}"
AFTER="${AFTER:-}"          # e.g. afterany:<jobid>:<jobid> to chain a group behind others
DEP_R0=(); [[ -n "$AFTER" ]] && DEP_R0=(--dependency="$AFTER")

submit_group () {  # $1 = group, $2 = partition, $3 = time, $4 = throttle, $5 = driver, $6... = labels
    local G="$1" PART="$2" TIME="$3" THR="$4" DRV="$5"; shift 5
    local LABELS=("$@")
    local R0_ARMS=() R0_SEEDS=() EU_ARMS=() TU_ARMS=()
    for L in "${LABELS[@]}"; do
        for S in "${SEEDS_LIST[@]}"; do
            R0_ARMS+=("${L}_eu"); R0_SEEDS+=("$S")
            EU_ARMS+=("${L}_eu"); TU_ARMS+=("${L}_tu")
        done
    done
    local N=${#R0_ARMS[@]}
    local R0=$(sbatch --parsable --nice="$NICE" --partition="$PART" --time=6:00:00 \
        --job-name="albench_r0_${G}" --array=0-$((N-1))%${THROTTLE_R0} "${DEP_R0[@]}" \
        --export=ALL,ROUNDS=0,DRIVER="$DRV",ARMS="${R0_ARMS[*]}",SEEDS="${R0_SEEDS[*]}" \
        bridge/al_bench_traj.sbatch)
    local EU=$(sbatch --parsable --nice="$NICE" --partition="$PART" --time="$TIME" \
        --job-name="albench_eu_${G}" --array=0-$((N-1))%${THR} --dependency=aftercorr:"$R0" \
        --export=ALL,ROUNDS=9,DRIVER="$DRV",ARMS="${EU_ARMS[*]}",SEEDS="${R0_SEEDS[*]}" \
        bridge/al_bench_traj.sbatch)
    local TU=$(sbatch --parsable --nice="$NICE" --partition="$PART" --time="$TIME" \
        --job-name="albench_tu_${G}" --array=0-$((N-1))%${THR} --dependency=aftercorr:"$R0" \
        --export=ALL,ROUNDS=9,DRIVER="$DRV",ARMS="${TU_ARMS[*]}",SEEDS="${R0_SEEDS[*]}" \
        bridge/al_bench_traj.sbatch)
    echo "group $G ($PART, $TIME, driver $DRV, after=${AFTER:-none}): round0=$R0 eu=$EU tu=$TU  tasks=$N  labels=${LABELS[*]}"
    echo "$(date -Is) group=$G partition=$PART round0=$R0 eu=$EU tu=$TU labels=${LABELS[*]}" >> al/job_ids_albench.txt
}

if [[ "$GRP" == *A* ]]; then
    submit_group A "$EUEVAL_PARTITION_GPU" 24:00:00 "$THROTTLE_A" al_bench.py sngp het_net bayesian postnet natpn mc_dropout_p05 dropconnect_p05
fi
if [[ "$GRP" == *B* ]]; then
    submit_group B "$EUEVAL_PARTITION_GPULONG" 3-00:00:00 "$THROTTLE_B" al_bench.py batchensemble subensemble
fi
if [[ "$GRP" == *S* ]]; then
    submit_group S "$EUEVAL_PARTITION_GPU" 24:00:00 "$THROTTLE_A" al_swag.py swag
fi
