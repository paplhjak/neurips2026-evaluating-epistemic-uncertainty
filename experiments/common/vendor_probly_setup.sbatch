#!/bin/bash
#SBATCH --job-name=vprobly
##SBATCH --partition=cpufast  # cluster-specific: set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --output=logs/vprobly_%j.log
# Environment of upstream probly: a clone of github.com/pwhofman/probly at 9b35ae48 in $EUEVAL_PROBLY_UPSTREAM
# (default $EUEVAL_WORKDIR/vendor/probly_9b35ae48), never modified; the adapters are the scripts in bridge/. Creates its
# own uv venv .venv (Python 3.13) from its uv.lock with the torch, laplace and benchmark groups only (not dev: no jax or
# transformers). The project itself is not installed: callers set PYTHONPATH=$EUEVAL_PROBLY_UPSTREAM/src (probly,
# probly_benchmark, pytraverse). Stops if the clone is not at the commit or has local changes. The probly fork
# ($EUEVAL_PROBLY_FORK) runs with this interpreter and PYTHONPATH=$EUEVAL_PROBLY_FORK/src.
# Submit from $EUEVAL_WORKDIR: sbatch bridge/vendor_probly_setup.sbatch
source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=$EUEVAL_SCRATCH/neurips2026_scratch/uv_cache UV_LINK_MODE=copy
V=$EUEVAL_PROBLY_UPSTREAM
cd "$V"
[[ "$(git rev-parse HEAD)" == 9b35ae488160979a0a3264fa82354ad7379b1f74 ]] || { echo "clone not at 9b35ae48" >&2; exit 1; }
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "clone has local changes" >&2; exit 1; }
[[ -x .venv/bin/python ]] || uv venv --python 3.13 .venv
uv sync --frozen --no-install-project --no-default-groups --group torch --group laplace --group benchmark
export PYTHONPATH="$V/src"
.venv/bin/python - <<PY
import sys, torch, probly, probly_benchmark.train, probly_benchmark.builders, probly.method.swag
print("python", sys.version.split()[0], "torch", torch.__version__, "probly", probly.__file__)
PY
git status --porcelain --untracked-files=no
