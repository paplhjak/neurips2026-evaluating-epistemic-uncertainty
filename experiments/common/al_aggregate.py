"""Active learning on CIFAR-10: accuracy and regret curves per acquisition strategy.

Reads $EUEVAL_WORKDIR/al/prod/*x9_e200/curve.json (test accuracy per round of each (strategy, seed) trajectory;
1000 initial labels, 9 rounds of 1000, 200-epoch retraining) and al/regret/*_al_*/metrics_{cross_entropy,zero_one}.json
(the in-job metrics of the fork of record for the model of each round, against the CIFAR-10H annotator distribution).
Writes reports/al_curves.csv (one row per strategy, seed and round: n_labeled, test_acc, aurec_ce, pareto_ce,
aurec_zo) and reports/al_curves.md (mean and standard deviation over seeds per strategy and round; NAUC, the mean
test accuracy over the checkpoints, and the mean log-loss AuReC over the checkpoints).
Run (CPU, a few minutes): $EUEVAL_PROBLY_RECORD/.venv/bin/python al_aggregate.py
"""
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)

import csv
import json
import pathlib
import statistics
from collections import defaultdict

REB = eueval_paths.WORKDIR

# --- accuracy curves -------------------------------------------------------
acc = {}  # (strategy, seed) -> {round: test_acc}
for f in REB.glob("al/prod/*x9_e200/curve.json"):
    c = json.load(open(f))
    acc[(c["strategy"], c["seed"])] = {p["round"]: p["test_acc"] for p in c["curve"]}

# --- regret metrics --------------------------------------------------------
reg = defaultdict(dict)  # (strategy, seed, round) -> {metric: value}
for mdir in REB.glob("al/regret/*_al_*"):
    name = mdir.name  # 20260725_al_<strategy>_seed<S>_r<R>  or _al_shared_seed<S>_r0
    parts = name.split("_")
    strategy = "_".join(parts[2:-2])
    seed = int(parts[-2].replace("seed", ""))
    rnd = int(parts[-1].replace("r", ""))
    for loss in ("cross_entropy", "zero_one"):
        mp = mdir / f"metrics_{loss}.json"
        if mp.exists():
            m = json.load(open(mp))
            reg[(strategy, seed, rnd)][f"aurec_{loss}"] = m["aurec"]
            reg[(strategy, seed, rnd)][f"pareto_{loss}"] = m["pareto_gap"]

strategies = sorted({s for s, _ in acc})
seeds = sorted({sd for _, sd in acc})
rounds = list(range(10))


def get_regret(strategy, seed, rnd, key):
    # Round 0: arms with their own round-0 run dir (native / benchmark-native /
    # SWAG arms evaluate their own round-0 model) take precedence; plain arms
    # share the seed's round-0 model, evaluated once under "shared".
    own = reg.get((strategy, seed, rnd), {}).get(key)
    if rnd == 0 and own is None and strategy != "ensemble":
        return reg.get(("shared", seed, 0), {}).get(key)
    return own


def mstd(vals, dec=4):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.{dec}f}"
    return f"{statistics.mean(vals):.{dec}f}±{statistics.stdev(vals):.{dec}f}"


rows = []
for strategy in strategies:
    for seed in seeds:
        if (strategy, seed) not in acc:
            continue
        for rnd in rounds:
            rows.append({
                "strategy": strategy, "seed": seed, "round": rnd,
                "n_labeled": 1000 * (rnd + 1),
                "test_acc": acc[(strategy, seed)].get(rnd),
                "aurec_ce": get_regret(strategy, seed, rnd, "aurec_cross_entropy"),
                "pareto_ce": get_regret(strategy, seed, rnd, "pareto_cross_entropy"),
                "aurec_zo": get_regret(strategy, seed, rnd, "aurec_zero_one"),
            })
with open(REB / "reports/al_curves.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

md = ["# Active learning on CIFAR-10 with CIFAR-10H regret evaluation", "",
      "Protocol: init 1000, +1000 x 9 rounds, 200-epoch cold retrains (paper recipe),",
      "full-pool scoring, V100-only. Regret evaluator: fixed mc_dropout (p=0.1, S=20)",
      "for single-model strategies; fork ensemble method for the ensemble arm;",
      "each benchmark-native / SWAG arm is evaluated with its own predictive.", ""]

for metric, label, dec in (("test_acc", "Test accuracy", 3),
                           ("aurec_ce", "AuReC (cross-entropy, lower better)", 4),
                           ("pareto_ce", "Pareto gap (cross-entropy)", 4)):
    md += [f"## {label} vs labeled budget", "",
           "| strategy | " + " | ".join(f"{1000*(r+1)}" for r in rounds) + " |",
           "|---" * (len(rounds) + 1) + "|"]
    for strategy in strategies:
        cells = []
        for rnd in rounds:
            vals = [r[metric] for r in rows
                    if r["strategy"] == strategy and r["round"] == rnd]
            cells.append(mstd(vals, dec))
        md.append(f"| {strategy} | " + " | ".join(cells) + " |")
    md.append("")

md += ["## Summary metrics (mean over checkpoints, +/- sd over seeds)", "",
       "| strategy | NAUC (acc) | final acc | regret-NAUC (CE AuReC) | final CE AuReC |",
       "|---|---|---|---|---|"]
for strategy in strategies:
    naucs, finals, rnaucs, rfinals = [], [], [], []
    for seed in seeds:
        if (strategy, seed) not in acc:
            continue
        accs = [acc[(strategy, seed)].get(r) for r in rounds]
        if None not in accs:
            naucs.append(statistics.mean(accs))
            finals.append(accs[-1])
        regs = [get_regret(strategy, seed, r, "aurec_cross_entropy") for r in rounds]
        regs = [v for v in regs if v is not None]
        if len(regs) == len(rounds):
            rnaucs.append(statistics.mean(regs))
        last = get_regret(strategy, seed, 9, "aurec_cross_entropy")
        if last is not None:
            rfinals.append(last)
    md.append(f"| {strategy} | {mstd(naucs)} | {mstd(finals)} | {mstd(rnaucs)} | {mstd(rfinals)} |")

(REB / "reports/al_curves.md").write_text("\n".join(md))
print("\n".join(md))
