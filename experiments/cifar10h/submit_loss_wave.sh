#!/bin/bash
# Acquisition arms of the 0/1-loss and the Brier decomposition on CIFAR-10 (all methods, seeds 1-3):
#   plain arms   (al_traj.sbatch, fork-of-record env): dropout/dropconnect/laplace/ensemble x eu,tu,au x zo,br = 24 x 3
#   native arms  (al_traj.sbatch):                     ddu/evidential x au,tu x zo,br (+ ddu_tu, log loss)    = 9 x 3
#   bench cheap  (al_bench_traj.sbatch, $EUEVAL_PARTITION_GPU): sngp het_net bayesian mc_dropout_p05
#                dropconnect_p05 x eu,tu,au x zo,br + postnet natpn x au,tu x zo,br                         = 38 x 3
#   bench heavy  ($EUEVAL_PARTITION_GPULONG): batchensemble subensemble x eu,tu,au x zo,br (after the
#                BatchEnsemble round-0 array)                                                               = 12 x 3
#   swag         (al_swag.py): swag x eu,tu,au x zo,br                                                       = 6 x 3
# The round-0 models are the cached ones shared with every other arm of the method.
# Environment: R0_BE, the job id of the BatchEnsemble round-0 array (required); NICE, THR, AFTER as in
# submit_au_wave.sh.
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
REB=$EUEVAL_WORKDIR
cd "$REB"
NICE="${NICE:-500}"; THR="${THR:-6}"
AFTER="${AFTER:-}"; DEP=(); [[ -n "$AFTER" ]] && DEP=(--dependency="$AFTER"); DEPX=""; [[ -n "$AFTER" ]] && DEPX=",$AFTER"
R0_BE="${R0_BE:?set R0_BE to the job id of the BatchEnsemble round-0 array}"
SEEDS=(1 2 3); LOSSES=(zo br); NOTIONS=(eu tu au)

# 1) plain + native (fork env, al_traj.sbatch)
STRATS=(); SEEDL=(); R0S=()
for f in dropout dropconnect laplace ensemble; do for n in "${NOTIONS[@]}"; do for l in "${LOSSES[@]}"; do
  for s in "${SEEDS[@]}"; do STRATS+=("${f}_${n}_${l}"); SEEDL+=("$s"); R0S+=(0); done; done; done; done
for f in ddu evidential; do for n in au tu; do for l in "${LOSSES[@]}"; do
  for s in "${SEEDS[@]}"; do STRATS+=("${f}_${n}_${l}"); SEEDL+=("$s"); R0S+=(0); done; done; done; done
for s in "${SEEDS[@]}"; do STRATS+=("ddu_tu"); SEEDL+=("$s"); R0S+=(0); done
J1=$(sbatch --parsable --nice="$NICE" --job-name=al_loss_plain --array=0-$(( ${#STRATS[@]} - 1 ))%${THR} "${DEP[@]}" \
     --export=ALL,STRATS="${STRATS[*]}",SEEDS="${SEEDL[*]}",EVAL_R0S="${R0S[*]}" bridge/al_traj.sbatch)
echo "plain+native loss arms: $J1 (${#STRATS[@]} tasks)"

# 2) benchmark-native cheap
ARMS=(); SEEDL=()
for lab in sngp het_net bayesian mc_dropout_p05 dropconnect_p05; do for n in "${NOTIONS[@]}"; do for l in "${LOSSES[@]}"; do
  for s in "${SEEDS[@]}"; do ARMS+=("${lab}_${n}_${l}"); SEEDL+=("$s"); done; done; done; done
for lab in postnet natpn; do for n in au tu; do for l in "${LOSSES[@]}"; do
  for s in "${SEEDS[@]}"; do ARMS+=("${lab}_${n}_${l}"); SEEDL+=("$s"); done; done; done; done
J2=$(sbatch --parsable --nice="$NICE" --partition="$EUEVAL_PARTITION_GPU" --time=24:00:00 --job-name=albench_loss_A \
     --array=0-$(( ${#ARMS[@]} - 1 ))%${THR} "${DEP[@]}" \
     --export=ALL,ROUNDS=9,DRIVER=al_bench.py,ARMS="${ARMS[*]}",SEEDS="${SEEDL[*]}" bridge/al_bench_traj.sbatch)
echo "benchmark-native loss arms: $J2 (${#ARMS[@]} tasks)"

# 3) heavy (subensemble caches exist; batchensemble caches come from its round-0 array)
ARMS=(); SEEDL=()
for lab in subensemble batchensemble; do for n in "${NOTIONS[@]}"; do for l in "${LOSSES[@]}"; do
  for s in "${SEEDS[@]}"; do ARMS+=("${lab}_${n}_${l}"); SEEDL+=("$s"); done; done; done; done
J3=$(sbatch --parsable --nice="$NICE" --partition="$EUEVAL_PARTITION_GPULONG" --time=3-00:00:00 --job-name=albench_loss_B \
     --array=0-$(( ${#ARMS[@]} - 1 ))%2 --dependency=afterany:"$R0_BE""$DEPX" \
     --export=ALL,ROUNDS=9,DRIVER=al_bench.py,ARMS="${ARMS[*]}",SEEDS="${SEEDL[*]}" bridge/al_bench_traj.sbatch)
echo "heavy loss arms: $J3 (${#ARMS[@]} tasks, after BE round-0 $R0_BE)"

# 4) swag
ARMS=(); SEEDL=()
for n in "${NOTIONS[@]}"; do for l in "${LOSSES[@]}"; do for s in "${SEEDS[@]}"; do ARMS+=("swag_${n}_${l}"); SEEDL+=("$s"); done; done; done
J4=$(sbatch --parsable --nice="$NICE" --partition="$EUEVAL_PARTITION_GPU" --time=24:00:00 --job-name=albench_loss_S \
     --array=0-$(( ${#ARMS[@]} - 1 ))%3 "${DEP[@]}" \
     --export=ALL,ROUNDS=9,DRIVER=al_swag.py,ARMS="${ARMS[*]}",SEEDS="${SEEDL[*]}" bridge/al_bench_traj.sbatch)
echo "swag loss arms: $J4 (${#ARMS[@]} tasks)"
echo "$(date -Is) loss_wave plain=$J1 benchA=$J2 benchB=$J3 swag=$J4" >> al/job_ids_albench.txt
