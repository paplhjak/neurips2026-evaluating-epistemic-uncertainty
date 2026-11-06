#!/bin/bash
# DCIC active learning of the nine benchmark-native methods with one label per image (dcic_al_bench.sbatch).
#   round-0 array: one task per (label, dataset, seed), ROUNDS=0 (trains and caches the shared round-0 model)
#   EU and TU arrays: the same task order, aftercorr on the round-0 array (task i waits for task i)
#   No AU arms (the own-code DCIC arms have none either).
# Writes the task lists bridge/tasks/dcic_al_<TAG>_{r0,eu,tu}.txt. Default datasets: MiceBone, Pig, Turkey, Plankton,
# shortest runs first. AFTER adds a dependency to the round-0 array; the job ids are appended to al/job_ids_albench.txt.
# Usage: DATASETS="mice_bone pig turkey plankton" bash bridge/submit_dcic_al_native.sh   (env NICE=0, THR=6, LABELS, SEEDS, TAG)
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
REB=$EUEVAL_WORKDIR
cd "$REB"
NICE="${NICE:-0}"; THR="${THR:-6}"
AFTER="${AFTER:-}"
DEP=(); [[ -n "$AFTER" ]] && DEP=(--dependency="$AFTER")
IFS=' ' read -r -a LABELS <<< "${LABELS:-sngp het_net bayesian postnet natpn mc_dropout_p05 dropconnect_p05 subensemble batchensemble}"
IFS=' ' read -r -a DATASETS <<< "${DATASETS:-mice_bone pig turkey plankton}"
IFS=' ' read -r -a SEEDS <<< "${SEEDS:-1 2 3}"
TAG="${TAG:-nat_$(echo "${DATASETS[*]}" | tr ' ' '-')}"
T=bridge/tasks; mkdir -p "$T"
: > "$T/dcic_al_${TAG}_r0.txt"; : > "$T/dcic_al_${TAG}_eu.txt"; : > "$T/dcic_al_${TAG}_tu.txt"
for ds in "${DATASETS[@]}"; do for l in "${LABELS[@]}"; do for s in "${SEEDS[@]}"; do
    echo "${l}_eu $ds $s" >> "$T/dcic_al_${TAG}_r0.txt"
    echo "${l}_eu $ds $s" >> "$T/dcic_al_${TAG}_eu.txt"
    echo "${l}_tu $ds $s" >> "$T/dcic_al_${TAG}_tu.txt"
done; done; done
N=$(wc -l < "$T/dcic_al_${TAG}_r0.txt")
NICE_ARG=(); [[ "$NICE" != 0 ]] && NICE_ARG=(--nice="$NICE")
R0=$(sbatch --parsable "${NICE_ARG[@]}" --time=8:00:00 --job-name=dcicalb_r0 --array=0-$((N-1))%${THR} "${DEP[@]}" \
     --export=ALL,ROUNDS=0,TASKFILE=$REB/$T/dcic_al_${TAG}_r0.txt bridge/dcic_al_bench.sbatch)
EU=$(sbatch --parsable "${NICE_ARG[@]}" --job-name=dcicalb_eu --array=0-$((N-1))%${THR} --dependency=aftercorr:"$R0" \
     --export=ALL,ROUNDS=8,TASKFILE=$REB/$T/dcic_al_${TAG}_eu.txt bridge/dcic_al_bench.sbatch)
TU=$(sbatch --parsable "${NICE_ARG[@]}" --job-name=dcicalb_tu --array=0-$((N-1))%${THR} --dependency=aftercorr:"$R0" \
     --export=ALL,ROUNDS=8,TASKFILE=$REB/$T/dcic_al_${TAG}_tu.txt bridge/dcic_al_bench.sbatch)
echo "DCIC AL native [$TAG]: round0=$R0 ($N tasks) eu=$EU tu=$TU"
echo "$(date -Is) dcic_al_native[$TAG] round0=$R0 eu=$EU tu=$TU" >> al/job_ids_albench.txt
