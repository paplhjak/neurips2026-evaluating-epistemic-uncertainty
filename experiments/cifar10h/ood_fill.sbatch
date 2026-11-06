#!/bin/bash
#SBATCH --job-name=ood_fill
#SBATCH --mem=64G
#SBATCH --output=logs/ood_fill_%A-%a.log
#SBATCH --error=logs/ood_fill_%A-%a.log
##SBATCH --partition=gpufast  # partition of the original runs; set SBATCH_PARTITION or pass --partition
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=2:30:00
#SBATCH --array=1-3
#
# OOD AUROC of SWAG and NatPN on the CIFAR-10 OOD pairs, with an MC-Dropout parity gate against the values logged on
# W&B (ood_fill.py).
#   task -> seed: SLURM_ARRAY_TASK_ID directly (seeds 1-3).
#
# Environment: the benchmark env, as in extended.sbatch and swag_controlled.sbatch stage 1
# (PYTHONPATH=$EUEVAL_PROBLY_BENCH/src, $EUEVAL_PROBLY_BENCH/.venv, Python 3.13). No fork-of-record stage is needed:
# ood_fill.py uses only probly and probly_benchmark from $EUEVAL_PROBLY_BENCH and swag.py, and its mutual-information
# score is checked at run time against the E_hat stored by the fork (maximum absolute difference about 4e-7).
#
# Data root: probly_benchmark/paths.py fixes DATA_PATH to the directory datasets/ in the home directory;
# $EUEVAL_DATA must point to the same directory. The five OOD sets are read from it (cifar100 10000, svhn 26032,
# textures/dtd 1880, places365 36500 small-val, mnist 10000 images; download=True returns early on existing files).
#
# Time per seed on a V100 (equal-size pairs: cifar100 10000, svhn 10000, textures 1880, places365 10000, mnist 10000,
# i.e. 41,880 images per side and 83,760 per set of pairs):
#   - mc_dropout: S = 100 forwards of 83,760 images (6-10 min of GPU with AMP) plus single-process decoding of the
#     datasets, about 20 min;
#   - natpn: S = 1, about 10 min;
#   - swag: method.pth load (about 1.1 GB) about 1 min; the OOD inputs are decoded once and cached in RAM (about
#     0.5 GB); 30 samples x (BatchNorm pass over the 45k augmented training images, about 12 s, + posterior draw on
#     the CPU, about 2 s, + forwards, about 3 s), about 20 min in total.
#   About 50 min per seed; the 2.5 h limit leaves a margin of about 3x.
#
# Finished rows of reports/ood_fill_seed<seed>.json are skipped on a rerun, so a requeued task only redoes the
# unfinished sets.

source "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}/bridge/paths.sh"
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
REB=$EUEVAL_WORKDIR

SEED=${SLURM_ARRAY_TASK_ID}
OOD_FILL="${OOD_FILL:-$EUEVAL_WORKDIR/bridge/ood_fill.py}"  # default: the installed copy in bridge/

echo "=== ood_fill seed=${SEED} script=${OOD_FILL} ==="
test -f "$OOD_FILL"
test -d "$EUEVAL_DATA/MNIST"           # data-root sanity (see header)
test -f "$REB/runs/20260728_wandb_swag_cifar10h_seed${SEED}/method.pth"

# Benchmark env (as extended.sbatch stage 1); bridge/ on PYTHONPATH for swag.py (ood_fill.py also inserts both paths
# itself).
PYTHONPATH=$EUEVAL_PROBLY_BENCH/src:$REB/bridge \
    $EUEVAL_PROBLY_BENCH/.venv/bin/python "$OOD_FILL" --seed "$SEED"

echo "----- $REB/reports/ood_fill_seed${SEED}.json -----"
cat "$REB/reports/ood_fill_seed${SEED}.json"
echo
echo "OOD FILL seed${SEED} COMPLETE"
