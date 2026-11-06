"""Active learning on DCIC under the annotator distribution: curves, oracle arms and acquisition statistics.

Reads $EUEVAL_WORKDIR/al_dcic/prod/*_n500+500x8/curve.json (test accuracy per round; 500 initial labels, 8 rounds of
500) and al_dcic/regret/20260726_aldcic_*/metrics_{cross_entropy,zero_one}.json (the in-job metrics of each round's
model). Writes reports/al_dcic_curves.csv (one row per dataset, strategy, seed and round: n_labeled, test_acc,
aurec_ce, pareto_ce, and acq_h_pstar_mean and acq_kl_mean, the mean H(p*) and KL(p* || h) over the acquired batch)
and reports/al_dcic_report.md (per dataset: the strategies ranked by NAUC, the final accuracy and log-loss AuReC, and
the acquisition statistics averaged over rounds and seeds). The oracle arms acquire by the realized components:
oracle_eu by E* = KL(p* || h), oracle_au by A* = H(p*), oracle_tu by T* = CE(p*, h).
Run (CPU, a few minutes): $EUEVAL_PROBLY_RECORD/.venv/bin/python al_dcic_aggregate.py
"""
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)

import csv
import json
import pathlib
import statistics
from collections import defaultdict

REB = eueval_paths.WORKDIR
ROUNDS = list(range(9))
DATASETS = ("pig", "mice_bone", "dcic_synthetic",
            "treeversity_6", "treeversity_1", "turkey", "plankton")

acc = {}    # (ds, strategy, seed) -> {round: acc}
diag = {}   # (ds, strategy, seed) -> {round: acquisition dict}
for f in REB.glob("al_dcic/prod/*_n500+500x8/curve.json"):
    c = json.load(open(f))
    key = (c["dataset"], c["strategy"], c["seed"])
    acc[key] = {p["round"]: p["test_acc"] for p in c["curve"]}
    diag[key] = {p["round"]: p.get("acquisition") for p in c["curve"]}

reg = defaultdict(dict)  # (ds, strategy, seed, round) -> metrics
for mdir in REB.glob("al_dcic/regret/20260726_aldcic_*"):
    parts = mdir.name.split("_")
    # 20260726 aldcic <ds...> <strategy...> seed<S> r<R>; ds may contain '_'
    seed = int(parts[-2].replace("seed", ""))
    rnd = int(parts[-1].replace("r", ""))
    body = "_".join(parts[2:-2])
    ds = next((d for d in DATASETS if body.startswith(d)), None)
    if ds is None:
        continue
    strategy = body[len(ds) + 1:]
    for loss in ("cross_entropy", "zero_one"):
        mp = mdir / f"metrics_{loss}.json"
        if mp.exists():
            m = json.load(open(mp))
            reg[(ds, strategy, seed, rnd)][f"aurec_{loss}"] = m["aurec"]
            reg[(ds, strategy, seed, rnd)][f"pareto_{loss}"] = m["pareto_gap"]


def get_reg(ds, strategy, seed, rnd, key):
    """Metric of a round; at round 0 the plain-network arms share the seed's round-0 model ('shared')."""
    if rnd == 0 and not (strategy.startswith(("ensemble", "evidential", "ddu"))):
        return reg.get((ds, "shared", seed, 0), {}).get(key)
    return reg.get((ds, strategy, seed, rnd), {}).get(key)


def mstd(vals, dec=4):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.{dec}f}"
    return f"{statistics.mean(vals):.{dec}f}±{statistics.stdev(vals):.{dec}f}"


rows = []
for (ds, strategy, seed), rounds_acc in acc.items():
    for rnd in ROUNDS:
        entry = {"dataset": ds, "strategy": strategy, "seed": seed, "round": rnd,
                 "n_labeled": 500 * (rnd + 1),
                 "test_acc": rounds_acc.get(rnd),
                 "aurec_ce": get_reg(ds, strategy, seed, rnd, "aurec_cross_entropy"),
                 "pareto_ce": get_reg(ds, strategy, seed, rnd, "pareto_cross_entropy")}
        d = diag.get((ds, strategy, seed), {}).get(rnd)
        if d:
            entry["acq_h_pstar_mean"] = d.get("h_pstar_mean")
            entry["acq_kl_mean"] = d.get("kl_pstar_model_mean")
        rows.append(entry)

if not rows:
    raise SystemExit("no DCIC curves found yet")
with open(REB / "reports/al_dcic_curves.csv", "w", newline="") as f:
    fieldnames = sorted({k for r in rows for k in r},
                        key=lambda k: (k not in ("dataset", "strategy", "seed", "round"), k))
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)

md = ["# DCIC active learning with oracle acquisition and regret evaluation", "",
      "Budgets 500+500x8 (9 checkpoints), probly DCIC recipe, V100-pinned.",
      "Oracle arms score the pool with the TRUE annotator distribution:",
      "oracle_eu = KL(p*||h) (realized regret), oracle_au = H(p*) (aleatoric",
      "trap control), oracle_tu = CE(p*, h) (true risk).", ""]

for ds in DATASETS:
    strategies = sorted({s for (d, s, _) in acc if d == ds})
    if not strategies:
        md += [f"## {ds}: (no completed trajectories yet)", ""]
        continue
    md += [f"## {ds}", "",
           "| strategy | NAUC (acc) | final acc | final CE AuReC | acq H(p*) | acq KL(p*‖h) |",
           "|---|---|---|---|---|---|"]
    scored = []
    for s in strategies:
        naucs, finals, rfinals, hs, kls = [], [], [], [], []
        for seed in (1, 2, 3):
            r_acc = acc.get((ds, s, seed))
            if not r_acc:
                continue
            vals = [r_acc.get(r) for r in ROUNDS]
            if None not in vals:
                naucs.append(statistics.mean(vals))
                finals.append(vals[-1])
            rf = get_reg(ds, s, seed, 8, "aurec_cross_entropy")
            if rf is not None:
                rfinals.append(rf)
            ds_diag = diag.get((ds, s, seed), {})
            h = [d["h_pstar_mean"] for d in ds_diag.values() if d]
            k = [d["kl_pstar_model_mean"] for d in ds_diag.values() if d]
            if h:
                hs.append(statistics.mean(h))
            if k:
                kls.append(statistics.mean(k))
        scored.append((statistics.mean(naucs) if naucs else -1, s,
                       mstd(naucs), mstd(finals), mstd(rfinals), mstd(hs, 3), mstd(kls, 3)))
    for _, s, a, b, c, d, e in sorted(scored, reverse=True):
        md.append(f"| {s} | {a} | {b} | {c} | {d} | {e} |")
    md.append("")

(REB / "reports/al_dcic_report.md").write_text("\n".join(md))
print("\n".join(md))
