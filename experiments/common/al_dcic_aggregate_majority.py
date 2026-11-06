"""Active learning on DCIC with one label per image: curves of the grid in al_dcic_majority/.

The counterpart of al_dcic_aggregate.py for the grid in which every arm is trained on one label per image (tag
20261005_aldcicmaj; 500 initial labels, 8 rounds of 500). Reads al_dcic_majority/prod/*_n500+500x8/curve.json and
al_dcic_majority/regret/20261005_aldcicmaj_*/metrics_{cross_entropy,zero_one,brier}.json; writes
al_dcic_majority_curves.csv (columns dataset, strategy, seed, round, n_labeled, test_acc, label_mode, aurec_ce,
aurec_zo, aurec_brier, acq_h_pstar_mean, acq_kl_mean) and al_dcic_majority_report.md (per dataset and strategy: NAUC
and mean log-loss AuReC over rounds 1-8, final accuracy).
Trajectories with fewer than 9 rounds are listed in the report. Strategies: the 18 arms of the grid (random,
margin, entropy, least_confidence, the oracle arms, and the EU/TU arms of the own-code methods) and the arms
<label>_<notion> of the nine benchmark-native methods of dcic_al_bench.py, which write into the same root and tag. The
native and benchmark-native arms evaluate their own round-0 model; the plain-network arms share the seed's round-0
model ('shared').
Output directory: $AL_DCIC_REPORTS if set, else $EUEVAL_WORKDIR/reports/.
Run (CPU, a few minutes): $EUEVAL_PROBLY_RECORD/.venv/bin/python al_dcic_aggregate_majority.py
"""
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)
import csv
import json
import os
import pathlib
import statistics
from collections import defaultdict

REB = eueval_paths.WORKDIR
ROOT = REB / "al_dcic_majority"
TAG = "20261005_aldcicmaj"
OUT = pathlib.Path(os.environ.get("AL_DCIC_REPORTS", REB / "reports"))
ROUNDS = list(range(9))
DATASETS = ("pig", "mice_bone", "dcic_synthetic", "treeversity_6", "treeversity_1", "turkey", "plankton")
LOSSES = ("cross_entropy", "zero_one", "brier")
# arms that evaluate their own round-0 model (not the shared plain network): the own-code native methods and the
# nine benchmark-native methods of dcic_al_bench.py (arm names <label>_<notion>)
NATIVE_PREFIXES = ("ensemble", "evidential", "ddu", "sngp", "het_net", "bayesian", "postnet", "natpn", "mc_dropout_p05",
                   "dropconnect_p05", "subensemble", "batchensemble")

acc, diag, incomplete = {}, {}, []
for f in ROOT.glob("prod/*_n500+500x8/curve.json"):
    c = json.load(open(f))
    key = (c["dataset"], c["strategy"], c["seed"])
    acc[key] = {p["round"]: p["test_acc"] for p in c["curve"]}
    diag[key] = {p["round"]: p.get("acquisition") for p in c["curve"]}
    if len(acc[key]) != len(ROUNDS):
        incomplete.append(f"{key}: {len(acc[key])} rounds")

reg = defaultdict(dict)
for mdir in ROOT.glob(f"regret/{TAG}_*"):
    parts = mdir.name.split("_")
    seed = int(parts[-2].replace("seed", "")); rnd = int(parts[-1].replace("r", ""))
    body = "_".join(parts[2:-2])
    ds = next((d for d in DATASETS if body.startswith(d)), None)
    if ds is None:
        continue
    strategy = body[len(ds) + 1:]
    for loss in LOSSES:
        mp = mdir / f"metrics_{loss}.json"
        if mp.exists():
            m = json.load(open(mp))
            reg[(ds, strategy, seed, rnd)][f"aurec_{loss}"] = m["aurec"]


def get_reg(ds, strategy, seed, rnd, key):
    if rnd == 0 and not strategy.startswith(NATIVE_PREFIXES):  # own round-0 run dir for the natives and the benchmark methods
        return reg.get((ds, "shared", seed, 0), {}).get(key)
    return reg.get((ds, strategy, seed, rnd), {}).get(key)


rows = []
for (ds, strategy, seed), rounds_acc in acc.items():
    for rnd in ROUNDS:
        entry = {"dataset": ds, "strategy": strategy, "seed": seed, "round": rnd, "n_labeled": 500 * (rnd + 1),
                 "test_acc": rounds_acc.get(rnd), "label_mode": "majority"}
        for loss, short in (("cross_entropy", "ce"), ("zero_one", "zo"), ("brier", "brier")):
            entry[f"aurec_{short}"] = get_reg(ds, strategy, seed, rnd, f"aurec_{loss}")
        d = diag.get((ds, strategy, seed), {}).get(rnd)
        if d:
            entry["acq_h_pstar_mean"] = d.get("h_pstar_mean"); entry["acq_kl_mean"] = d.get("kl_pstar_model_mean")
        rows.append(entry)
if not rows:
    raise SystemExit("no majority-label DCIC curves found yet")
OUT.mkdir(exist_ok=True)
with open(OUT / "al_dcic_majority_curves.csv", "w", newline="") as f:
    fieldnames = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("dataset", "strategy", "seed", "round"), k))
    w = csv.DictWriter(f, fieldnames=fieldnames); w.writeheader(); w.writerows(rows)

md = ["# DCIC active learning, every arm trained on one label per image", "",
      f"Trajectories: {len(acc)} of {len(DATASETS) * 18 * 3}; incomplete: {len(incomplete)}", ""]
for ds in DATASETS:
    strategies = sorted({s for (d, s, _) in acc if d == ds})
    if not strategies:
        md += [f"## {ds}: no completed trajectories yet", ""]; continue
    md += [f"## {ds}", "", "| strategy | seeds | NAUC acc (rounds 1-8) | final acc | mean CE AuReC (rounds 1-8) |", "|---|---|---|---|---|"]
    for s in strategies:
        seeds = sorted(sd for (d, st, sd) in acc if d == ds and st == s)
        nauc = [statistics.mean(acc[(ds, s, sd)][r] for r in ROUNDS[1:] if r in acc[(ds, s, sd)]) for sd in seeds]
        fin = [acc[(ds, s, sd)].get(8) for sd in seeds]
        ce = [statistics.mean(v for v in (get_reg(ds, s, sd, r, "aurec_cross_entropy") for r in ROUNDS[1:]) if v is not None) if any(get_reg(ds, s, sd, r, "aurec_cross_entropy") is not None for r in ROUNDS[1:]) else None for sd in seeds]
        def ms(v, dec=4):
            v = [x for x in v if x is not None]
            return "-" if not v else (f"{v[0]:.{dec}f}" if len(v) == 1 else f"{statistics.mean(v):.{dec}f}±{statistics.stdev(v):.{dec}f}")
        md.append(f"| {s} | {len(seeds)} | {ms(nauc)} | {ms(fin)} | {ms(ce)} |")
    md.append("")
if incomplete:
    md += ["## Incomplete trajectories", ""] + [f"- {x}" for x in incomplete] + [""]
(OUT / "al_dcic_majority_report.md").write_text("\n".join(md))
print(f"{len(acc)} trajectories, {len(rows)} rows -> {OUT}/al_dcic_majority_curves.csv; incomplete {len(incomplete)}")
