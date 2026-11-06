# shellcheck shell=bash
# Paths of the experiment pipelines for the SLURM and shell scripts: the same variables as paths.py (see its docstring
# for the meaning and the defaults). Every .sbatch and .sh of experiments/ sources this file after its #SBATCH header:
#     source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
# sbatch passes the submitting shell's environment to the job (--export=ALL is Slurm's default), so the variables are
# set once in the shell that submits. Cluster-specific SLURM settings are not part of the scripts:
#   partition   set SBATCH_PARTITION (Slurm's own input variable) or pass --partition; the submit scripts that choose a
#               partition per job read EUEVAL_PARTITION_GPU and EUEVAL_PARTITION_GPULONG. The partitions of the
#               original cluster remain in the scripts as commented-out ##SBATCH lines.
#   nice        pass --nice=N to sbatch if the cluster asks for it
#   logs        #SBATCH --output/--error are relative (logs/...): submit from $EUEVAL_WORKDIR, where logs/ must exist

# Defaults: the two vendored probly checkouts, the face databases and the local copy of the results.
: "${EUEVAL_PROBLY_UPSTREAM:=${EUEVAL_WORKDIR:-}/vendor/probly_9b35ae48}"
: "${EUEVAL_PROBLY_FORK:=${EUEVAL_WORKDIR:-}/vendor/probly_fork_cr}"
if [ -n "${EUEVAL_SCRATCH:-}" ]; then
    : "${EUEVAL_FACEBASE:=$EUEVAL_SCRATCH/facebase/benchmarks/databases_aligned}"
fi
if [ -n "${EUEVAL_LOCAL:-}" ]; then
    : "${EUEVAL_MIRROR:=$EUEVAL_LOCAL/mirror}"
fi
export EUEVAL_PROBLY_UPSTREAM EUEVAL_PROBLY_FORK
[ -n "${EUEVAL_FACEBASE:-}" ] && export EUEVAL_FACEBASE
[ -n "${EUEVAL_MIRROR:-}" ] && export EUEVAL_MIRROR

# Variables without a default that are unset are reported (a script fails later if it needs one of them).
_eueval_unset=""
for _v in EUEVAL_WORKDIR EUEVAL_PROBLY_RECORD EUEVAL_PROBLY_BENCH EUEVAL_DATA EUEVAL_SCRATCH EUEVAL_FACES \
          EUEVAL_IMAGENET_SHARDS EUEVAL_APPA_REAL_SRC; do
    [ -z "${!_v:-}" ] && _eueval_unset="$_eueval_unset $_v"
done
[ -n "$_eueval_unset" ] && echo "paths.sh: unset (needed only by the scripts that use them):$_eueval_unset" >&2
unset _v _eueval_unset
