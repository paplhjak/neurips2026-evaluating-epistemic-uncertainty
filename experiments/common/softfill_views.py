"""Views and true components of the Evidential runs on Treeversity#1, seeds 2 and 3, under the annotator distribution.

For these two cells the archive inventory (notion_views_v2_labels.inv_dcic_archive) yields earlier runs, the newest
ones with a stored decomposition, while the OOD scores come from the models of
ood_dcic/20260506_main_evidential_treeversity_1_seed{2,3}.json. The directories
runs_dcic_softfill/20260506_soft_evidential_treeversity_1_seed{2,3} hold the predictions and decompositions of these
20260506 models, computed with the fork of record. This script computes their views with
notion_views_v2_labels.run_views and their true components and Pareto gaps with true_components_pareto.process,
against the same per-seed oracle runs as the archive inventory, so that all views of the two cells come from one model.
Writes <out>/notion_views_softfill.csv (the columns of the notion_views_v2 rows) and <out>/true_components_softfill.csv
(dataset 'treeversity_1_soft', the columns of the true_components_pareto.py shards).
Run (CPU, fork-of-record environment): $EUEVAL_PROBLY_RECORD/.venv/bin/python softfill_views.py --out /abs/dir
"""
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)
import argparse
import csv
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import notion_views_v2_labels as NV  # noqa: E402
import true_components_pareto as TC  # noqa: E402

REB = eueval_paths.WORKDIR
SOFTFILL = REB / "runs_dcic_softfill"


def write(path, rows):
    """CSV with the union of the rows' keys as columns, in order of first appearance."""
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    if not a.out.is_absolute():
        raise SystemExit("--out must be absolute")
    a.out.mkdir(parents=True, exist_ok=True)
    items = [it for it in NV.inv_dcic_archive()
             if it["method"] == "evidential" and it["dataset"] == "treeversity_1" and it["seed"] in (2, 3)]
    assert len(items) == 2, items
    views, comps = [], []
    for it in items:
        d = SOFTFILL / f"20260506_soft_evidential_treeversity_1_seed{it['seed']}"
        assert (d / "decomposition_cross_entropy.npz").exists(), d
        print(f"{d.name}: replaces {it['run']} (oracle {it['oracle'].name})", flush=True)
        for loss, v in NV.run_views(d, it["oracle"]).items():
            views.append({"family": "dcic_archive", "run": d.name, "method": "evidential", "dataset": "treeversity_1",
                          "seed": it["seed"], "round": "", "loss": loss} | v)
        item = {"dataset": "treeversity_1_soft", "method": "evidential", "seed": it["seed"], "run": d.name, "dir": d,
                "oracle": it["oracle"], "kind": "cls", "losses": ("cross_entropy", "brier", "zero_one")}
        for loss in item["losses"]:
            comps.append({"dataset": item["dataset"], "method": "evidential", "seed": it["seed"], "loss": loss,
                          "run": d.name, "mfvi_prefix": False} | TC.process(item, loss, True))
    write(a.out / "notion_views_softfill.csv", views)
    write(a.out / "true_components_softfill.csv", comps)
    print(f"wrote {len(views)} view rows and {len(comps)} component rows to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
