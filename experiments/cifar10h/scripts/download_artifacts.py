"""Download the artifacts of the verification probe (manifests/wandb_base_probe.json) from W&B, digest-pinned.

Each artifact of the manifest is fetched from the W&B project probly/cifar10-benchmark, its digest is compared with the
manifest, and it is stored in $EUEVAL_WORKDIR/artifacts/<artifact name>_v<k>/; a summary is written to
artifacts/download_report.json. Network I/O only, no GPU:
    $EUEVAL_PROBLY_BENCH/.venv/bin/python scripts/download_artifacts.py
"""
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import json
import pathlib

import wandb

HOME = pathlib.Path.home()
MANIFEST = eueval_paths.WORKDIR / "manifests/wandb_base_probe.json"
DEST = eueval_paths.WORKDIR / "artifacts"

api = wandb.Api(timeout=120)
manifest = json.load(open(MANIFEST))
report = []
for e in manifest["entries"]:
    art = api.artifact(e["artifact"])
    if art.digest != e["digest"]:
        raise RuntimeError(f"digest mismatch for {e['artifact']}: api={art.digest} manifest={e['digest']}")
    dest = DEST / e["artifact"].split("/")[-1].replace(":", "_")
    path = art.download(root=str(dest))
    files = sorted(p.name for p in pathlib.Path(path).iterdir())
    report.append({"artifact": e["artifact"], "digest": art.digest, "size": e["size"],
                   "dir": str(dest), "files": files})
    print("OK", e["artifact"], "->", dest, files, flush=True)

json.dump(report, open(DEST / "download_report.json", "w"), indent=1)
print("ALL DOWNLOADS COMPLETE")
