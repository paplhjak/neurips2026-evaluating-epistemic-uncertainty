#!/usr/bin/env python3
"""Pareto gaps of the pair (A_hat, E_hat) with each estimate divided by its standard deviation.

Uses true_components_pareto.py (imported as tcp) unchanged for the inputs (tcp.arrays), the selective sweep, the
non-dominated fronts, IGD+, the scaling of risk and regret by their full-coverage means and the normalization by the
random ordering. For every requested (run, loss) it computes the gap of the pair with the three single-estimate curves
E, A and T = A + E added ('pairaug') on four direction grids:

  z361   cos t * A_hat / sd(A_hat) + sin t * E_hat / sd(E_hat), 361 angles t in [0, 2 pi)   the grid of the paper
  z91    the same with 91 angles                                                             resolution check
  z1441  the same with 1441 angles                                                           resolution check
  raw91  cos t * A_hat + sin t * E_hat, 91 angles (the grid of true_components_pareto.py)    comparison grid

sd is the standard deviation over the test inputs (1 if it is 0). Every standardized score is still a weighted sum
w1 A_hat + w2 E_hat with w1 = cos t / sd(A_hat) and w2 = sin t / sd(E_hat), so all grids approximate the same
achievable surface and differ only in the weights they contain. When the two estimates differ in scale by orders of
magnitude (for DDU the epistemic estimate is a feature-space log-density), the raw grid holds almost no mixture of the
two; the standardized grid spreads its directions over the mixtures.

The Pareto gaps reported in the paper are the column nsgap_pairaug_z361. The other columns: nsgap_pairaug_<grid> for
the other grids; nsgap_pair_z361 (the pair on z361 without the single curves); nsgap_E, nsgap_A, nsgap_T (the single
estimates; T is computed for every method, DDU included); sd_A, sd_E, n; sec_<grid> (seconds per grid). All gaps use
risk and regret divided by their full-coverage means and are divided by the gap of the random ordering (0 = optimal
surface, 1 = random).

Input: --runs, a CSV with the columns run and loss that names the (run, loss) pairs to compute. The run names are
looked up in the inventories cifar, cifar_se_mlp, dcic_soft and dcic_rerun_soft of tcp, the APPA-REAL tags 20261021
and 20261021fk, and the two Evidential runs on Treeversity#1 of softfill_views.py; names not found are printed and
make the exit status 1. --grids restricts the computed grids (on runs with a large front, z1441 can take hours).
Run (fork-of-record environment, bridge/ on the path; one SLURM array task per shard, see the .sbatch):
  python true_components_pareto_scaled.py --runs /abs/runs.csv --shard i --nshards n --out /abs/shard_i.csv
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import true_components_pareto as tcp  # noqa: E402

# (name, standardize the estimates, number of angles)
GRIDS = (("raw91", False, 91), ("z91", True, 91), ("z361", True, 361), ("z1441", True, 1441))


def items():
    """The runs that --runs can name: the inventories cifar, cifar_se_mlp, dcic_soft and dcic_rerun_soft, APPA-REAL
    tags 20261021 and 20261021fk, and the two Evidential Treeversity#1 runs of softfill_views.py."""
    out = []
    for name in ("cifar", "cifar_se_mlp", "dcic_soft", "dcic_rerun_soft"):
        out += list(tcp.INVENTORIES[name]())
    out += list(tcp.inv_appa("20261021")) + list(tcp.inv_appa("20261021fk"))
    for s in (2, 3):
        d = tcp.REB / f"runs_dcic_softfill/20260506_soft_evidential_treeversity_1_seed{s}"
        out.append({"dataset": "treeversity_1_soft", "method": "evidential", "seed": s, "run": d.name, "dir": d,
                    "oracle": tcp.RUNS_ARCHIVE / f"20260504_main_oracle_treeversity_1_seed{s}", "kind": "cls",
                    "losses": ("cross_entropy",)})
    return out


def pair_front(a, e, curves, n_dir, chunk=91):
    """Exact non-dominated set of the n_dir direction curves with the single-estimate curves (aug) and without them
    (plain), merged chunk by chunk of directions to bound the memory. Reads T* and E* of the current item from CUR."""
    th = 2 * np.pi * np.arange(n_dir) / n_dir
    acc = np.concatenate(curves) if curves else np.empty((0, 3))
    acc, _ = tcp.front(acc) if len(acc) else (acc, None)
    plain = np.empty((0, 3))
    for i in range(0, n_dir, chunk):
        pts = np.concatenate([tcp.sweep(np.cos(t) * a + np.sin(t) * e, CUR["t"], CUR["e"]) for t in th[i:i + chunk]])
        pf, _ = tcp.front(pts)
        acc, _ = tcp.front(np.concatenate([acc, pf]))
        plain, _ = tcp.front(np.concatenate([plain, pf]))
    return acc, plain


CUR = {}                         # T* ("t") and E* ("e") of the (run, loss) being processed
ACTIVE = {g[0] for g in GRIDS}   # the grids to compute; --grids restricts them


def process(item, loss):
    """The row of one (run, loss); see the module docstring for the columns."""
    a_hat, e_hat, a_star, e_star = tcp.arrays(item, loss)
    t_star = a_star + e_star
    CUR["t"], CUR["e"] = t_star, e_star
    lams = np.linspace(0.5, 1.0, tcp.N_LAMBDA)
    scale = np.array([1.0, 1.0 / max(t_star.mean(), 1e-300), 1.0 / max(e_star.mean(), 1e-300)])
    ref = np.concatenate([tcp.sweep((1 - l) * a_star + l * e_star, t_star, e_star) for l in lams]) * scale
    g_rand, _ = tcp.igd_plus(ref, np.array([[0.0, t_star.mean(), e_star.mean()]]) * scale)
    singles = {"E": e_hat, "A": a_hat, "T": a_hat + e_hat}
    curves = {k: tcp.sweep(v, t_star, e_star) for k, v in singles.items()}
    row = {"n": len(a_hat), "sd_A": float(a_hat.std()), "sd_E": float(e_hat.std())}
    for k, c in curves.items():
        f, _ = tcp.front(c)
        row[f"nsgap_{k}"] = tcp.igd_plus(ref, f * scale)[0] / g_rand
    sa, se = (a_hat.std() or 1.0), (e_hat.std() or 1.0)
    for name, std, n_dir in [g for g in GRIDS if g[0] in ACTIVE]:
        a, e = (a_hat / sa, e_hat / se) if std else (a_hat, e_hat)
        t1 = time.time()
        aug, plain = pair_front(a, e, list(curves.values()), n_dir)
        row[f"nsgap_pairaug_{name}"] = tcp.igd_plus(ref, aug * scale)[0] / g_rand
        if name == "z361":
            row["nsgap_pair_z361"] = tcp.igd_plus(ref, plain * scale)[0] / g_rand
        row[f"sec_{name}"] = round(time.time() - t1, 1)
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--grids", nargs="*", default=None, help="subset of raw91 z91 z361 z1441")
    args = ap.parse_args()
    if args.grids:
        ACTIVE.clear(); ACTIVE.update(args.grids)
    if not args.out.is_absolute():
        raise SystemExit("--out must be absolute")
    want = {}
    with open(args.runs, newline="") as fh:
        for r in csv.DictReader(fh):
            want.setdefault(r["run"], set()).add(r["loss"])
    seen, jobs = set(), []
    for it in items():
        if it["run"] in want and it["run"] not in seen:
            seen.add(it["run"])
            jobs += [(it, loss) for loss in sorted(want[it["run"]])]
    missing = sorted(set(want) - seen)
    if missing:
        print(f"MISSING {len(missing)} runs: {missing[:10]}", flush=True)
    jobs = [j for i, j in enumerate(jobs) if i % args.nshards == args.shard]
    if args.limit:
        jobs = jobs[: args.limit]
    rows, fails, t0 = [], 0, time.time()
    for it, loss in jobs:
        t1 = time.time()
        try:
            r = process(it, loss)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {it['run']}/{loss}: {exc!r}", flush=True)
            fails += 1
            continue
        rows.append({"dataset": it["dataset"], "method": it["method"], "seed": it["seed"], "loss": loss,
                     "run": it["run"]} | r)
        gaps = " ".join(f"{g}={r.get(f'nsgap_pairaug_{g}', float('nan')):.4f}" for g in ("raw91", "z91", "z361", "z1441"))
        print(f"  {it['run']}/{loss}: n={r['n']} sdE/sdA={r['sd_E'] / max(r['sd_A'], 1e-300):.3g} {gaps} "
              f"({time.time() - t1:.0f}s)", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} rows, {fails} failed, {len(missing)} runs missing, {time.time() - t0:.0f}s")
    return 0 if not fails and not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
