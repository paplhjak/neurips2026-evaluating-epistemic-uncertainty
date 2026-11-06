"""Download the artifacts of a manifest (argument: its path) from W&B into $EUEVAL_WORKDIR/artifacts, digest-pinned.

An artifact directory with a .download_ok marker is skipped. Network I/O only, no GPU:
    $EUEVAL_PROBLY_BENCH/.venv/bin/python scripts/download_from_manifest.py manifests/wandb_bridge_manifest.json
"""
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)
import json, pathlib, sys
import wandb

manifest_path = pathlib.Path(sys.argv[1])
DEST = eueval_paths.WORKDIR / "artifacts"
api = wandb.Api(timeout=120)
report = []
for e in json.load(open(manifest_path))["entries"]:
    dest = DEST / e["artifact"].split("/")[-1].replace(":", "_")
    marker = dest / ".download_ok"
    if marker.exists():
        print("SKIP (cached)", e["artifact"], flush=True)
        continue
    art = api.artifact(e["artifact"])
    if art.digest != e["digest"]:
        raise RuntimeError(f"digest mismatch {e['artifact']}: api={art.digest} manifest={e['digest']}")
    art.download(root=str(dest))
    marker.write_text(art.digest)
    report.append(e["artifact"])
    print("OK", e["artifact"], flush=True)
print("ALL DOWNLOADS COMPLETE:", len(report), "new")
