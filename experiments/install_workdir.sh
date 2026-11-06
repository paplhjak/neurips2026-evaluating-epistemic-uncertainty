#!/usr/bin/env bash
# Install the experiment scripts into $EUEVAL_WORKDIR in the flat layout from which they run:
#   experiments/{common,cifar10h,dcic,appa_real}/*      -> $EUEVAL_WORKDIR/bridge/        (+ paths.py, paths.sh)
#   experiments/{dcic,appa_real}/tasks/*                -> $EUEVAL_WORKDIR/bridge/tasks/
#   experiments/cifar10h/scripts/*                      -> $EUEVAL_WORKDIR/scripts/       (+ paths.py, paths.sh)
#   experiments/cifar10h/manifests/wandb_*.json         -> $EUEVAL_WORKDIR/manifests/
#   experiments/cifar10h/manifests/artifacts_se_mlp_manifest.json -> $EUEVAL_WORKDIR/artifacts_se_mlp/manifest.json
#   experiments/appa_real/cfg/appa_real.yaml            -> $EUEVAL_WORKDIR/appa/cfg/appa_real.yaml
# The scripts import each other by module name from bridge/, and the SLURM scripts call bridge/<script> relative to
# $EUEVAL_WORKDIR, so they run from this layout only. ${EUEVAL_*} placeholders in the YAML files are expanded here
# (every variable they name must be set). README files are not copied. Existing files are kept unless --force is given.
# Usage: EUEVAL_WORKDIR=/abs/workdir experiments/install_workdir.sh [--force]
set -euo pipefail
: "${EUEVAL_WORKDIR:?set EUEVAL_WORKDIR (experiments/README.md)}"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
W="$EUEVAL_WORKDIR"
mkdir -p "$W/bridge/tasks" "$W/scripts" "$W/manifests" "$W/artifacts_se_mlp" "$W/appa/cfg" "$W/logs"

put() {  # put SRC DEST: copy unless DEST exists (or --force)
    if [ -e "$2" ] && [ "$FORCE" = 0 ]; then
        echo "exists, kept: $2"
    else
        cp -p "$1" "$2"
    fi
}
expand() {  # expand ${EUEVAL_*} placeholders of a text file into DEST
    if [ -e "$2" ] && [ "$FORCE" = 0 ]; then
        echo "exists, kept: $2"
    else
        python3 -c 'import os, re, sys; s = open(sys.argv[1]).read(); \
missing = sorted({v for v in re.findall(r"\$\{(EUEVAL_\w+)\}", s) if v not in os.environ}); \
sys.exit("unset: " + " ".join(missing)) if missing else None; \
open(sys.argv[2], "w").write(re.sub(r"\$\{(EUEVAL_\w+)\}", lambda m: os.environ[m.group(1)], s))' "$1" "$2"
    fi
}

for d in common cifar10h dcic appa_real; do
    for f in "$HERE/$d"/*; do
        [ -f "$f" ] || continue
        case "$f" in
            *.yaml) expand "$f" "$W/bridge/$(basename "$f")" ;;
            *.md) ;;
            *) put "$f" "$W/bridge/$(basename "$f")" ;;
        esac
    done
done
for d in dcic appa_real; do
    for f in "$HERE/$d/tasks"/*; do put "$f" "$W/bridge/tasks/$(basename "$f")"; done
done
for f in "$HERE/cifar10h/scripts"/* "$HERE/common/paths.py" "$HERE/common/paths.sh"; do
    put "$f" "$W/scripts/$(basename "$f")"
done
put "$HERE/cifar10h/manifests/wandb_base_probe.json" "$W/manifests/wandb_base_probe.json"
put "$HERE/cifar10h/manifests/wandb_bridge_manifest.json" "$W/manifests/wandb_bridge_manifest.json"
put "$HERE/cifar10h/manifests/artifacts_se_mlp_manifest.json" "$W/artifacts_se_mlp/manifest.json"
expand "$HERE/appa_real/cfg/appa_real.yaml" "$W/appa/cfg/appa_real.yaml"
echo "installed into $W: $(ls "$W/bridge" | wc -l) entries in bridge/, $(ls "$W/bridge/tasks" | wc -l) task files"
