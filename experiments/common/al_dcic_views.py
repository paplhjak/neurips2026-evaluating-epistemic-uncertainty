"""Per-run views of the models retrained in the DCIC active-learning experiment.

Runs notion_views_v2.run_views over the regret directories of the two DCIC active-learning grids:
  soft      al_dcic/regret/20260726_aldcic_<ds>_<strategy>_seed<S>_r<R>             (annotator distribution)
  majority  al_dcic_majority/regret/20261005_aldcicmaj_<ds>_<strategy>_seed<S>_r<R>  (one label per image)
Only the strategies of the grids (STRATEGIES) and the shared round-0 model of the plain-network arms ('shared') are
read; other directory names are printed and skipped. Oracle: 20260504_main_oracle_<ds>_seed<S>, the oracle run of the
in-job metrics (the active-learning scripts take the newest *_main_oracle_<ds>_seed<S>, and there is one per cell).
Check: under the log and 0/1 losses the generalized area of the epistemic estimate, aurec_E, equals the 'aurec' of the
fork's in-job metrics_<loss>.json (same function, decomposition and p*); the absolute difference is written per row.
Columns: those of notion_views_v2 plus label_mode, strategy, learner (the 'method' of metrics_cross_entropy.json),
fork_aurec and fork_aurec_absdiff. One CSV per shard; --merge concatenates the shards.
Run: sbatch --array=0-15 bridge/al_dcic_views.sbatch, then the merge job (see the .sbatch).
"""
from __future__ import annotations
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)

import argparse
import csv
import json
import pathlib
import re
import sys
import time

HOME = pathlib.Path.home()
REB = eueval_paths.WORKDIR
sys.path.insert(0, str(REB / "bridge"))
import notion_views_v2 as NV  # noqa: E402  (puts the archive, selective_areas and brier on sys.path)

STRATEGIES = ("random", "margin", "entropy", "least_confidence", "oracle_eu", "oracle_au", "oracle_tu",
              "dropout_eu", "dropout_tu", "dropconnect_eu", "dropconnect_tu", "laplace_eu", "laplace_tu",
              "ensemble_eu", "ensemble_tu", "evidential_eu", "evidential_tu", "ddu_eu", "shared",
              # the nine benchmark-native methods of dcic_al_bench.py (one-label grid only)
              *(f"{m}_{n}" for m in ("sngp", "het_net", "bayesian", "postnet", "natpn", "mc_dropout_p05", "dropconnect_p05",
                                     "subensemble", "batchensemble") for n in ("eu", "tu", "au")))
GRIDS = {"soft": (REB / "al_dcic" / "regret", "20260726_aldcic"),
         "majority": (REB / "al_dcic_majority" / "regret", "20261005_aldcicmaj")}
ID_COLS = ("family", "label_mode", "run", "strategy", "learner", "dataset", "seed", "round", "loss", "align",
           "fork_aurec", "fork_aurec_absdiff")


def inventory(modes):
    """Regret directories of the requested grids that match a grid strategy."""
    ds_alt = "|".join(sorted(NV.DCIC, key=len, reverse=True))
    st_alt = "|".join(sorted(STRATEGIES, key=len, reverse=True))
    for mode in modes:
        root, tag = GRIDS[mode]
        pat = re.compile(rf"^{tag}_({ds_alt})_({st_alt})_seed(\d+)_r(\d+)$")
        for d in sorted(root.glob(f"{tag}_*")):
            m = pat.match(d.name)
            if not m:
                print(f"  SKIP {mode} {d.name}: not a grid strategy", flush=True)
                continue
            ds, seed = m.group(1), int(m.group(3))
            yield {"family": "dcic_al", "label_mode": mode, "run": d.name, "strategy": m.group(2), "dataset": ds,
                   "seed": seed, "round": int(m.group(4)), "dir": d,
                   "oracle": NV.RUNS_ARCHIVE / f"20260504_main_oracle_{ds}_seed{seed}"}


def merge(outdir: pathlib.Path, out: pathlib.Path) -> int:
    """Concatenate outdir/shard_*.csv (in shard order) into out."""
    rows, keys = [], []
    for f in sorted(outdir.glob("shard_*.csv"), key=lambda p: int(p.stem.split("_")[1])):
        with open(f, newline="") as fh:
            r = csv.DictReader(fh)
            keys += [k for k in r.fieldnames if k not in keys]
            rows += list(r)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"merged {len(rows)} rows -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modes", nargs="*", default=list(GRIDS))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", type=pathlib.Path, help="directory of shard_*.csv to concatenate into --out")
    args = ap.parse_args()
    if not args.out.is_absolute():
        raise SystemExit("--out must be absolute")
    if args.merge:
        return merge(args.merge, args.out)
    items = [it for i, it in enumerate(inventory(args.modes)) if i % args.nshards == args.shard]
    rows, t0, fails = [], time.time(), 0
    for n_done, item in enumerate(items, 1):
        try:
            vs = NV.run_views(item["dir"], item["oracle"])
            learner = json.loads((item["dir"] / "metrics_cross_entropy.json").read_text())["method"]
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {item['run']}: {exc!r}", flush=True)
            fails += 1
            continue
        for loss, v in vs.items():
            fork = None
            mf = item["dir"] / f"metrics_{loss}.json"
            if loss in ("cross_entropy", "zero_one") and mf.exists():
                fork = float(json.loads(mf.read_text())["aurec"])
            ids = {k: item[k] for k in ("family", "label_mode", "run", "strategy", "dataset", "seed", "round")}
            ids |= {"learner": learner, "loss": loss, "fork_aurec": fork,
                    "fork_aurec_absdiff": None if fork is None else abs(v["aurec_E"] - fork)}
            rows.append(ids | v)
        if n_done % 50 == 0:
            print(f"  {n_done}/{len(items)} runs ({time.time() - t0:.0f}s)", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    keys = list(ID_COLS) + sorted({k for r in rows for k in r} - set(ID_COLS))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    worst = max((r["fork_aurec_absdiff"] for r in rows if r["fork_aurec_absdiff"] is not None), default=None)
    print(f"wrote {args.out}: {len(rows)} rows from {len(items) - fails} runs, {fails} failed, "
          f"max |aurec_E - fork aurec| = {worst}, {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
