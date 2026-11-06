#!/bin/bash
# Aleatoric acquisition arms (_au) for every method of the pool, and total arms (_tot) for the Dirichlet methods, whose
# "_tu" arms acquire by the entropy of the mean, the fork's aleatoric estimate. 48 trajectories (16 arms x 3 seeds):
#   own-code and fork-native arms (al_traj.sbatch, fork-of-record env):
#       dropout_au dropconnect_au laplace_au ensemble_au ddu_au evidential_tot
#   benchmark-native arms (al_bench_traj.sbatch, $EUEVAL_PARTITION_GPU):
#       sngp_au het_net_au bayesian_au mc_dropout_p05_au dropconnect_p05_au postnet_tot natpn_tot
#   benchmark-native heavy arms ($EUEVAL_PARTITION_GPULONG, after group B's round-0 array of submit_al_bench.sh):
#       batchensemble_au subensemble_au
#   swag_au (al_swag.py, after group S's round-0 array)
# The round-0 models are the cached ones shared with the EU and TU arms; no round-0 jobs are submitted here.
# Environment: R0_B and R0_S, the job ids of the round-0 arrays of groups B and S of submit_al_bench.sh (required);
# NICE, THR (array %N), AFTER (an optional dependency of every array).
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
REB=$EUEVAL_WORKDIR
cd "$REB"
NICE="${NICE:-500}"
THR="${THR:-6}"
SEEDS=(1 2 3)
R0_B="${R0_B:?set R0_B to the job id of the group-B round-0 array}"   # group B round-0 array (batchensemble s1-3, subensemble s1-3)
R0_S="${R0_S:?set R0_S to the job id of the group-S round-0 array}"   # group S round-0 array (swag s1-3)
AFTER="${AFTER:-}"           # optional dependency, e.g. afterok:<job id>; applied to every array
DEP1=(); [[ -n "$AFTER" ]] && DEP1=(--dependency="$AFTER")
DEPX=""; [[ -n "$AFTER" ]] && DEPX=",$AFTER"

# 1) plain + fork-native arms
STRATS=(); SEEDL=(); R0S=()
for st in dropout_au dropconnect_au laplace_au ensemble_au ddu_au evidential_tot; do
  for s in "${SEEDS[@]}"; do STRATS+=("$st"); SEEDL+=("$s"); R0S+=(0); done
done
J1=$(sbatch --parsable --nice="$NICE" --job-name=al_au_plain --array=0-$(( ${#STRATS[@]} - 1 ))%${THR} "${DEP1[@]}" \
     --export=ALL,STRATS="${STRATS[*]}",SEEDS="${SEEDL[*]}",EVAL_R0S="${R0S[*]}" bridge/al_traj.sbatch)
echo "plain/native AU arms: $J1 (${#STRATS[@]} tasks)"

# 2) benchmark-native cheap arms
ARMS=(); SEEDL=()
for l in sngp het_net bayesian mc_dropout_p05 dropconnect_p05; do
  for s in "${SEEDS[@]}"; do ARMS+=("${l}_au"); SEEDL+=("$s"); done
done
for l in postnet natpn; do
  for s in "${SEEDS[@]}"; do ARMS+=("${l}_tot"); SEEDL+=("$s"); done
done
J2=$(sbatch --parsable --nice="$NICE" --partition="$EUEVAL_PARTITION_GPU" --time=24:00:00 --job-name=albench_au_A \
     --array=0-$(( ${#ARMS[@]} - 1 ))%${THR} "${DEP1[@]}" \
     --export=ALL,ROUNDS=9,DRIVER=al_bench.py,ARMS="${ARMS[*]}",SEEDS="${SEEDL[*]}" bridge/al_bench_traj.sbatch)
echo "benchmark-native AU/tot arms: $J2 (${#ARMS[@]} tasks)"

# 3) heavy benchmark-native arms, per-task after group B's round-0 task i
ARMS=(); SEEDL=()
for l in batchensemble subensemble; do
  for s in "${SEEDS[@]}"; do ARMS+=("${l}_au"); SEEDL+=("$s"); done
done
J3=$(sbatch --parsable --nice="$NICE" --partition="$EUEVAL_PARTITION_GPULONG" --time=3-00:00:00 --job-name=albench_au_B \
     --array=0-$(( ${#ARMS[@]} - 1 ))%2 --dependency=aftercorr:"$R0_B""$DEPX" \
     --export=ALL,ROUNDS=9,DRIVER=al_bench.py,ARMS="${ARMS[*]}",SEEDS="${SEEDL[*]}" bridge/al_bench_traj.sbatch)
echo "heavy AU arms: $J3 (${#ARMS[@]} tasks, aftercorr $R0_B)"

# 4) swag_au, per-task after group S's round-0 task i
ARMS=(swag_au swag_au swag_au); SEEDL=(1 2 3)
J4=$(sbatch --parsable --nice="$NICE" --partition="$EUEVAL_PARTITION_GPU" --time=24:00:00 --job-name=albench_au_S \
     --array=0-2%3 --dependency=aftercorr:"$R0_S""$DEPX" \
     --export=ALL,ROUNDS=9,DRIVER=al_swag.py,ARMS="${ARMS[*]}",SEEDS="${SEEDL[*]}" bridge/al_bench_traj.sbatch)
echo "swag_au arms: $J4 (3 tasks, aftercorr $R0_S)"
echo "$(date -Is) au_wave plain=$J1 benchA=$J2 benchB=$J3 swag=$J4" >> al/job_ids_albench.txt
