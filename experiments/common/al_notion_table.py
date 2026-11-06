"""Active learning on CIFAR-10 by uncertainty notion: accuracy and regret of each method's EU, AU and TU arms.

Reads reports/al_curves.csv (written by al_aggregate.py) and the metrics_cross_entropy.json of the static CIFAR-10H
runs. Arm name -> (method, notion):
  <label>_eu|_tu|_au|_tot for the benchmark-native and SWAG arms; bald = mc_dropout/eu, dropout_tu|au = mc_dropout;
  laplace = laplace/eu, laplace_tu|au; ensemble = ensemble/eu, ensemble_tu|au; dropconnect_eu|tu|au (post hoc,
  p = 0.1); evidential_eu|tu|tot, ddu_eu|au. For the Dirichlet methods (evidential, postnet, natpn) the '_tu' arm
  acquires by the entropy of the Dirichlet mean, which is the fork's aleatoric estimate; it is therefore reported under
  'au', and the '_tot' arm (A + E) under 'tu'.
Per method and notion: NAUC (mean test accuracy over rounds 1-9) and the mean log-loss AuReC over the same rounds,
averaged over the seeds with complete trajectories; the static log-loss AuReC of the method; the Spearman correlation
between the AL accuracy of each notion and the static regret ranking; counts of methods whose aleatoric arm is at least
as good as their epistemic arm. Writes reports/al_notion_table.md. Any Python with numpy and scipy.
"""
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)
import collections, csv, pathlib, re
import numpy as np
from scipy.stats import spearmanr

REB = eueval_paths.WORKDIR
rows = list(csv.DictReader(open(REB / "reports/al_curves.csv")))
DIRICHLET = {"evidential", "postnet", "natpn"}
BENCH = ["sngp", "batchensemble", "het_net", "bayesian", "subensemble", "postnet", "natpn", "mc_dropout_p05",
         "dropconnect_p05", "swag", "evidential", "ddu"]

def arm_to_method_notion(arm):
    if arm in ("random", "margin", "entropy", "least_confidence"):
        return None
    if arm == "bald": return ("mc_dropout", "eu")
    if arm in ("dropout_tu", "dropout_au"): return ("mc_dropout", arm.split("_")[1])
    if arm == "laplace": return ("laplace", "eu")
    if arm == "ensemble": return ("ensemble", "eu")
    m = re.match(r"^(.+)_(eu|tu|au|tot)$", arm)
    if not m:
        return None
    label, notion = m.group(1), m.group(2)
    if label == "dropconnect":  # post-hoc p=0.1 arm; the dropconnect of the static runs is the native p=0.5 one
        label = "dropconnect_p01"
    if label in DIRICHLET:
        notion = {"tu": "au", "tot": "tu", "eu": "eu", "au": "au"}[notion]
    return (label, notion)

acc = collections.defaultdict(lambda: collections.defaultdict(list))
reg = collections.defaultdict(lambda: collections.defaultdict(list))
per_seed = collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rows:
    if r["test_acc"] == "" or int(r["round"]) == 0:
        continue
    per_seed[r["strategy"]][int(r["seed"])][int(r["round"])] = (float(r["test_acc"]), float(r["aurec_ce"]) if r["aurec_ce"] else None)
for arm, seeds in per_seed.items():
    mn = arm_to_method_notion(arm)
    if mn is None:
        continue
    a = [np.mean([v[0] for v in rs.values()]) for rs in seeds.values() if len(rs) == 9]
    g = [np.mean([v[1] for v in rs.values() if v[1] is not None]) for rs in seeds.values() if len(rs) == 9 and all(v[1] is not None for v in rs.values())]
    if a: acc[mn[0]][mn[1]] = a
    if g: reg[mn[0]][mn[1]] = g
random_acc = np.mean([np.mean([v[0] for v in rs.values()]) for rs in per_seed["random"].values()])
random_reg = np.mean([np.mean([v[1] for v in rs.values()]) for rs in per_seed["random"].values()])

# static log-loss AuReC per method from the CIFAR-10H runs
import json
static = collections.defaultdict(list)
for d in sorted((REB / "runs").glob("2026072*_wandb_*_cifar10h_seed*")):
    if "__smoke" in d.name: continue
    meth = re.sub(r"^\d{8}_wandb_", "", d.name.rsplit("_seed", 1)[0]).replace("_cifar10h", "")
    f = d / "metrics_cross_entropy.json"
    if f.exists() and meth not in ("swag_swa", "sgd_ctl"):
        static[meth].append(json.load(open(f))["aurec"])
static = {m: float(np.mean(v)) for m, v in static.items()}

lines = ["# Active learning by acquisition notion (CIFAR-10, 3 seeds, rounds 1-9)", "",
         f"random control: NAUC acc {random_acc:.4f}, regret-NAUC (CE) {random_reg:.4f}", "",
         "| method | acc EU | acc AU | acc TU | best notion (acc) | regret EU | regret AU | regret TU | best notion (regret) | static CE AuReC |",
         "|---|---|---|---|---|---|---|---|---|---|"]
methods = sorted(acc, key=lambda m: -max(np.mean(v) for v in acc[m].values()))
tab = {}
for m in methods:
    A = {n: (np.mean(acc[m][n]) if n in acc[m] else None) for n in ("eu", "au", "tu")}
    G = {n: (np.mean(reg[m][n]) if n in reg[m] else None) for n in ("eu", "au", "tu")}
    ba = max((n for n in A if A[n] is not None), key=lambda n: A[n]) if any(v is not None for v in A.values()) else "-"
    bg = min((n for n in G if G[n] is not None), key=lambda n: G[n]) if any(v is not None for v in G.values()) else "-"
    f = lambda x: "-" if x is None else f"{x:.4f}"
    st = static.get(m.replace("dropconnect_p01", "dropconnect"))
    tab[m] = (A, G)
    lines.append(f"| {m} | {f(A['eu'])} | {f(A['au'])} | {f(A['tu'])} | {ba} | {f(G['eu'])} | {f(G['au'])} | {f(G['tu'])} | {bg} | {'-' if st is None else f'{st:.4f}'} |")
lines.append("")
# cross-view agreement per notion
for notion in ("eu", "au", "tu"):
    pairs = [(np.mean(acc[m][notion]), static[m.replace('dropconnect_p01', 'dropconnect')]) for m in methods
             if notion in acc[m] and m.replace("dropconnect_p01", "dropconnect") in static and m != "dropconnect_p01"]
    if len(pairs) >= 4:
        rho = spearmanr([p[0] for p in pairs], [-p[1] for p in pairs]).correlation
        lines.append(f"- Spearman(AL accuracy with {notion.upper()} acquisition, static regret rank), n={len(pairs)}: agreement {rho:+.2f}")
# within-method notion wins
wins = collections.Counter()
for m, (A, G) in tab.items():
    if all(A[n] is not None for n in ("eu", "au")):
        wins["acc: AU >= EU"] += A["au"] >= A["eu"]; wins["acc pairs"] += 1
    if all(G[n] is not None for n in ("eu", "au")):
        wins["regret: AU <= EU"] += G["au"] <= G["eu"]; wins["regret pairs"] += 1
lines += ["", f"- Aleatoric arm at least as good as epistemic arm on AL accuracy: {wins['acc: AU >= EU']}/{wins['acc pairs']} methods",
          f"- Aleatoric arm at least as good as epistemic arm on CE regret: {wins['regret: AU <= EU']}/{wins['regret pairs']} methods"]
out = REB / "reports/al_notion_table.md"
out.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
