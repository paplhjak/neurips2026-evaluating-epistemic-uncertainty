"""True components and Pareto gaps per (run, loss) on CIFAR-10H, DCIC and APPA-REAL.

For every run of the chosen inventories and every loss, reads the per-input estimates A_hat, E_hat and the realized
components A*, E* (the regret of the run's predictor) and T* = A* + E*, exactly as the views scripts compute them
(arrays), and writes one CSV row with the quantities (a) and (b) below. Runs in the fork-of-record environment
($EUEVAL_PROBLY_RECORD/.venv with numba, paretoset and scipy) with bridge/ on the path.

Inventories (--datasets):
  cifar              CIFAR-10H: notion_views_v2_labels.inv_cifar_static (runs/<date>_wandb_<method>_cifar10h_seed<s>),
                     oracle run 20260505_main_oracle_cifar10h_seed0; losses log, Brier, 0/1
  cifar_se_mlp       the CIFAR-10H SubEnsemble with MLP heads (runs_cifar_se_mlp/20261022_wandb_subensemble_*)
  dcic               DCIC, one label per image: runs_dcic/20260906_bench_* for the nine benchmark-native methods and
                     runs_dcic_labels/*_lbl_<method>_hard_* for the six own-code methods; seeds 1-3, the eight real
                     datasets; the oracle run of each (dataset, seed); losses log, Brier, 0/1
  dcic_soft          DCIC, annotator distribution: the six own-code methods from the archive and post-hoc runs and the
                     nine benchmark-native methods from runs_dcic_labels (label_mode soft); dataset names get the
                     suffix '_soft'
  dcic_soft_archive  the four own-code methods of dcic_soft that come from the archive
  dcic_rerun         MFVI and SubEnsemble on the probly fork (runs_dcic_fork/20261021_fk_*) and SWAG on upstream probly
                     (runs_dcic_up/20261020_up_swag_*), one label per image
  dcic_rerun_soft    the same methods under the annotator distribution (suffix '_soft')
  appa               APPA-REAL: appa/runs/<tag>_main_<method>_appa_real_seed<s> (tag --appa-tag; Evidential is
                     evidential_ce_kl0), oracle run appa/runs/20261005_main_oracle_appa_real_seed0; losses squared and
                     absolute (appa_views.truth)

Per (run, loss):
  (a) rho_AE = Spearman(A*, E*) and rho_TE = Spearman(T*, E*) over the test inputs; sep_naurec_Tstar, the n-AuReC of
      T* used as the score, and sep_naurc_Estar, the n-AuRC of E* used as the score; n-AuReC and n-AuRC of the
      estimates E and A (naurec_E, naurc_E, naurec_A, naurc_A; selective areas, ties averaged, selective_areas.py);
      rho_Ahat_Ehat = Spearman(A_hat, E_hat); n, mean_astar, mean_regret.
  (b) Pareto gaps, under the log, Brier, squared and absolute losses (GAP_LOSSES) for methods with an epistemic
      estimate. Every threshold k = 1..N of an ordering gives the selective point (1 - coverage, risk, regret) (ties
      averaged; the empty selector k = 0 has no selective risk and is left out). The optimal surface S* collects the
      orderings by (1 - lambda) A* + lambda E* for N_LAMBDA = 51 values of lambda in [1/2, 1]. The achievable surfaces
      are those of the single estimates E, A and T = A + E (one curve each; DDU has no total estimate) and of the
      pair, the orderings by cos(t) A_hat + sin(t) E_hat for N_DIR = 91 angles t in [0, 2 pi) ('pair'), also with the
      three single curves added ('pairaug'). The distance from S* is IGD+ (Ishibuchi et al. 2015), computed against
      the non-dominated points of the achievable surface (a lossless reduction) and divided by the IGD+ of the random
      ordering (0 = S*, 1 = random). Every gap is computed on the raw axes (gap_*, ngap_*) and with risk and regret
      divided by their full-coverage means (sgap_*, nsgap_*), which makes the three axes unitless. negE_pair and
      negA_pair give the fraction of S* points whose nearest point of the pair puts a negative weight on E or A.
      The pair grid of this script uses the raw scales of the two estimates; true_components_pareto_scaled.py
      recomputes the pair's gap with each estimate divided by its standard deviation over the test inputs.

HetNet has no epistemic estimate and enters (a) only. mfvi_prefix marks the MFVI (bayesian) rows on DCIC that do not
come from runs_dcic_fork. Run (one SLURM array task per shard; see true_components_pareto.sbatch):
  python true_components_pareto.py --datasets cifar dcic appa --shard i --nshards n --out /abs/shard_i.csv
--no-gap skips (b); --limit and --only restrict the items of a shard.
"""
from __future__ import annotations
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)

import argparse
import csv
import math
import pathlib
import re
import sys
import time

import numpy as np

HOME = pathlib.Path.home()
ARCHIVE = eueval_paths.PROBLY_RECORD
REB = eueval_paths.WORKDIR
RUNS_ARCHIVE = ARCHIVE / "experiments/epistemic_eval/runs"
for p in (str(ARCHIVE), str(ARCHIVE / "src"), str(REB / "bridge")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numba  # noqa: E402
from numba import prange  # noqa: E402
from paretoset import paretoset  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import appa_views as AV  # noqa: E402
import brier as BR  # noqa: E402
import notion_views_v2_labels as NV  # noqa: E402
import selective_areas as SA  # noqa: E402

REAL = ("benthic", "mice_bone", "pig", "plankton", "quality_mri", "treeversity_1", "treeversity_6", "turkey")
FORK6 = ("ensemble", "evidential", "ddu", "mc_dropout", "laplace", "dropconnect")  # own-code DCIC methods
APPA_METHODS = ("mc_dropout", "mc_dropout_p05", "dropconnect_p05", "ensemble", "batchensemble", "subensemble",
                "bayesian", "swag", "laplace", "sngp", "het_net", "ddu", "evidential_ce_kl0", "postnet", "natpn")
NO_EPISTEMIC = ("het_net",)
NO_TOTAL = ("ddu",)
# N_LAMBDA values of lambda for S*, N_DIR directions of the pair grid
N_LAMBDA, N_DIR = 51, 91
GAP_LOSSES = ("cross_entropy", "brier", "squared", "absolute")


# ------------------------------------------------------------------------------------------------ inventories
def inv_cifar():
    """CIFAR-10H runs of the views' cifar_static inventory."""
    for it in NV.inv_cifar_static():
        yield {"dataset": "cifar10h", "method": it["method"], "seed": it["seed"], "run": it["run"], "dir": it["dir"],
               "oracle": it["oracle"], "kind": "cls", "losses": ("cross_entropy", "brier", "zero_one")}


def inv_dcic():
    """DCIC, one label per image: benchmark-native methods from runs_dcic, own-code methods from runs_dcic_labels."""
    cells = {}
    for it in NV.inv_dcic_bench():
        if it["method"] not in FORK6 and it["dataset"] in REAL and it["seed"] in (1, 2, 3):
            cells[(it["method"], it["dataset"], it["seed"])] = it
    for it in NV.inv_dcic_labels():
        if it["label_mode"] == "hard" and it["method"] in FORK6 and it["dataset"] in REAL and it["seed"] in (1, 2, 3):
            key = (it["method"], it["dataset"], it["seed"])
            if key in cells:
                raise SystemExit(f"two runs for {key}")
            cells[key] = it
    for (m, ds, s), it in sorted(cells.items()):
        yield {"dataset": ds, "method": m, "seed": s, "run": it["run"], "dir": it["dir"], "oracle": it["oracle"],
               "kind": "cls", "losses": ("cross_entropy", "brier", "zero_one")}


def inv_dcic_soft():
    """DCIC under the annotator distribution: the six own-code methods from the archive and post-hoc runs (trained on
    the annotator distributions) and the nine benchmark-native methods from runs_dcic_labels (label_mode soft).
    Dataset names get the suffix '_soft'."""
    cells = {}
    for it in list(NV.inv_dcic_archive()) + list(NV.inv_dcic_bench()):   # own-code: archive (4) + post hoc (2)
        if it["method"] in FORK6 and it["dataset"] in REAL and it["seed"] in (1, 2, 3):
            cells[(it["method"], it["dataset"], it["seed"])] = it
    for it in NV.inv_dcic_labels():
        if (it.get("family") == "dcic_labels" and it["label_mode"] == "soft" and it["method"] not in FORK6
                and it["dataset"] in REAL and it["seed"] in (1, 2, 3)):
            key = (it["method"], it["dataset"], it["seed"])
            if key in cells:
                raise SystemExit(f"two runs for {key}")
            cells[key] = it
    for (m, ds, s), it in sorted(cells.items()):
        yield {"dataset": f"{ds}_soft", "method": m, "seed": s, "run": it["run"], "dir": it["dir"],
               "oracle": it["oracle"], "kind": "cls", "losses": ("cross_entropy", "brier", "zero_one")}


def inv_dcic_soft_archive():
    """The four own-code methods of inv_dcic_soft that come from the archive (MC Dropout, Ensemble, DDU, Evidential)."""
    for it in inv_dcic_soft():
        if it["method"] in ("mc_dropout", "ensemble", "ddu", "evidential"):
            yield it


def inv_appa(tag: str = "20261021"):
    """APPA-REAL runs <tag>_main_<method>_appa_real_seed<s> of the methods in APPA_METHODS."""
    oracle = REB / "appa/runs/20261005_main_oracle_appa_real_seed0"
    for d in sorted((REB / "appa/runs").glob(f"{tag}_main_*_appa_real_seed[0-9]")):
        m = re.match(rf"^{tag}_main_(.+)_appa_real_seed(\d+)$", d.name)
        if not m or m.group(1) not in APPA_METHODS:
            continue
        method = "evidential" if m.group(1) == "evidential_ce_kl0" else m.group(1)
        yield {"dataset": "appa_real", "method": method, "seed": int(m.group(2)), "run": d.name, "dir": d,
               "oracle": oracle, "kind": "appa", "losses": ("squared", "absolute")}


def _dcic_reruns(kind: str):
    """MFVI and SubEnsemble trained with the probly fork at 55007c6c (runs_dcic_fork/20261021_fk_*) and SWAG trained
    with upstream probly 9b35ae48 (runs_dcic_up/20261020_up_swag_*), for kind 'hard' (one label per image) or 'soft'
    (annotator distribution); seeds 1-3 of the eight real datasets, runs with a stored decomposition only."""
    pats = [(REB / "runs_dcic_fork", re.compile(r"^20261021_fk_(bayesian|subensemble)_(hard|soft)_(.+)_seed(\d+)$")),
            (REB / "runs_dcic_up", re.compile(r"^20261020_up_(swag)_(hard|soft)_(.+)_seed(\d+)$"))]
    for root, pat in pats:
        for d in sorted(root.glob("2026102*")):
            m = pat.match(d.name)
            if not m or m.group(2) != kind or m.group(3) not in REAL or int(m.group(4)) not in (1, 2, 3):
                continue
            if not (d / "decomposition_cross_entropy.npz").exists():
                continue
            ds, s = m.group(3), int(m.group(4))
            yield {"dataset": ds if kind == "hard" else f"{ds}_soft", "method": m.group(1), "seed": s, "run": d.name,
                   "dir": d, "oracle": RUNS_ARCHIVE / f"20260504_main_oracle_{ds}_seed{s}", "kind": "cls",
                   "losses": ("cross_entropy", "brier", "zero_one")}


def inv_cifar_se_mlp():
    """The CIFAR-10H SubEnsemble with MLP heads (runs_cifar_se_mlp/, built by cifar_se_mlp.py)."""
    orc = RUNS_ARCHIVE / "20260505_main_oracle_cifar10h_seed0"
    for d in sorted((REB / "runs_cifar_se_mlp").glob("20261022_wandb_subensemble_cifar10h_seed*")):
        m = re.match(r"^20261022_wandb_subensemble_cifar10h_seed(\d+)$", d.name)
        if m and (d / "decomposition_cross_entropy.npz").exists():
            yield {"dataset": "cifar10h", "method": "subensemble", "seed": int(m.group(1)), "run": d.name, "dir": d,
                   "oracle": orc, "kind": "cls", "losses": ("cross_entropy", "brier", "zero_one")}


def inv_dcic_rerun():
    yield from _dcic_reruns("hard")


def inv_dcic_rerun_soft():
    yield from _dcic_reruns("soft")


INVENTORIES = {"cifar": inv_cifar, "dcic": inv_dcic, "dcic_soft": inv_dcic_soft,
               "dcic_soft_archive": inv_dcic_soft_archive, "appa": inv_appa,
               "dcic_rerun": inv_dcic_rerun, "dcic_rerun_soft": inv_dcic_rerun_soft, "cifar_se_mlp": inv_cifar_se_mlp}


# ------------------------------------------------------------------------------------------------ per-image arrays
def arrays(item: dict, loss: str):
    """(a_hat, e_hat, a_star, regret) as float64 arrays in the oracle's order, as the views scripts compute them.

    Log and 0/1 losses: estimates from decomposition_<loss>.npz, components from notion_views_v2.ce_zo_arrays. Brier
    loss: estimates and components from predictions.npz with brier.py. APPA-REAL: estimates from
    decomposition_<loss>.npz, components from appa_views.truth on the predictive mean.
    """
    run, orc = item["dir"], item["oracle"]
    pz = np.load(orc / "p_star.npz")
    p_star = np.asarray(pz["p_star"], np.float64)
    p_star = p_star / p_star.sum(1, keepdims=True)
    if item["kind"] == "appa":
        blob = np.load(run / "predictions.npz", allow_pickle=False)
        q = AV.bma(blob, NV.schema_of(blob.files))
        dec = np.load(run / f"decomposition_{loss}.npz")
        o = np.load(orc / f"oracle_{loss}.npz")
        NV.alignment(dec["indices"], o["indices"], pz["indices"])
        if not np.array_equal(np.asarray(blob["indices"]), np.asarray(dec["indices"])):
            raise RuntimeError("predictions and decomposition indices differ")
        a_star, regret = AV.truth(loss, p_star, q)
        return np.asarray(dec["A_hat"], np.float64), np.asarray(dec["E_hat"], np.float64), a_star, regret
    if loss in ("cross_entropy", "zero_one"):
        dec = np.load(run / f"decomposition_{loss}.npz")
        o = np.load(orc / f"oracle_{loss}.npz")
        NV.alignment(dec["indices"], o["indices"], pz["indices"])
        a_star, regret = NV.ce_zo_arrays(loss, dec["H_hat"], p_star)
        return np.asarray(dec["A_hat"], np.float64), np.asarray(dec["E_hat"], np.float64), a_star, regret
    blob = np.load(run / "predictions.npz", allow_pickle=False)
    preds = {k: blob[k] for k in blob.files if k != "indices"}
    schema = NV.schema_of(blob.files)
    if blob["indices"].shape[0] != p_star.shape[0]:
        raise RuntimeError("brier: n mismatch vs p_star")
    NV.alignment(blob["indices"], pz["indices"], pz["indices"])
    a_hat, e_hat = BR.brier_decomposition(preds, schema)
    bma = np.asarray(BR.brier_bma(preds, schema), np.float64)
    regret = np.asarray(BR.brier_regret_f64(p_star, bma), np.float64)
    a_star = np.asarray(BR.brier_a_star_f64(p_star), np.float64)
    return np.asarray(a_hat, np.float64), np.asarray(e_hat, np.float64), a_star, regret


# ------------------------------------------------------------------------------------------------ surfaces
def sweep(score: np.ndarray, t_star: np.ndarray, e_star: np.ndarray) -> np.ndarray:
    """Selective (1 - coverage, risk, regret) for k = 1..N of the ordering by score (lowest accepted first), ties
    averaged (the expected curve under random tie-breaking)."""
    n = len(score)
    order = np.argsort(score, kind="stable")
    ss, ts, es = score[order], t_star[order], e_star[order]
    starts = np.flatnonzero(np.concatenate(([True], ss[1:] != ss[:-1])))
    if len(starts) < n:  # ties
        counts = np.diff(np.append(starts, n))
        ts = np.repeat(np.add.reduceat(ts, starts) / counts, counts)
        es = np.repeat(np.add.reduceat(es, starts) / counts, counts)
    k = np.arange(1, n + 1, dtype=np.float64)
    return np.column_stack((1.0 - k / n, np.cumsum(ts) / k, np.cumsum(es) / k))


def front(points: np.ndarray, tags: np.ndarray | None = None):
    """Non-dominated points (every axis minimized, duplicates removed) and, if given, their tags."""
    mask = paretoset(points, sense=["min", "min", "min"], distinct=True)
    return points[mask], (tags[mask] if tags is not None else None)


# For each reference point: the one-sided distance d+ to its nearest achievable point, and that point's index.
@numba.njit(parallel=True, fastmath=False, cache=False)
def _igd_plus(ref, ach):
    n = ref.shape[0]
    out = np.empty(n)
    arg = np.empty(n, dtype=np.int64)
    for i in prange(n):
        r0, r1, r2 = ref[i, 0], ref[i, 1], ref[i, 2]
        best, bj = np.inf, -1
        for j in range(ach.shape[0]):
            d0 = ach[j, 0] - r0
            d1 = ach[j, 1] - r1
            d2 = ach[j, 2] - r2
            s = (d0 * d0 if d0 > 0 else 0.0) + (d1 * d1 if d1 > 0 else 0.0) + (d2 * d2 if d2 > 0 else 0.0)
            if s < best:
                best, bj = s, j
        out[i] = math.sqrt(best)
        arg[i] = bj
    return out, arg


def igd_plus(ref: np.ndarray, ach: np.ndarray):
    """IGD+ of the achievable points ach with respect to the reference points ref, and the index of the nearest
    achievable point of every reference point."""
    d, arg = _igd_plus(np.ascontiguousarray(ref), np.ascontiguousarray(ach))
    return float(d.mean()), arg


def pareto_gaps(a_hat, e_hat, a_star, e_star, singles: dict[str, np.ndarray], with_pair: bool) -> dict:
    """Pareto gaps of the single estimates in singles and, with with_pair, of the pair on the N_DIR-direction grid.

    Computed on the raw axes (prefix '') and with risk and regret divided by their full-coverage means (prefix 's');
    the raw IGD+ adds the unitless coverage to risk and regret in the units of the loss. Columns: gap_<name> (IGD+)
    and ngap_<name> (divided by gap_random, the IGD+ of the random ordering) for the singles, pair and pairaug;
    negE_pair, negA_pair; npair_gain and npairaug_gain (best single gap minus the pair's, normalized); n_sstar and
    front_pair (sizes of S* and of the pair's front).
    """
    t_star = a_star + e_star
    lams = np.linspace(0.5, 1.0, N_LAMBDA)
    s_star = np.concatenate([sweep((1 - l) * a_star + l * e_star, t_star, e_star) for l in lams])
    out = {"n_sstar": len(s_star)}
    rnd = np.array([[0.0, t_star.mean(), e_star.mean()]])   # random ordering: its front is the coverage-1 point
    fronts, tagged = {}, None
    curves = {}
    for name, s in singles.items():
        curves[name] = sweep(s, t_star, e_star)
        fronts[name], _ = front(curves[name])
    if with_pair:
        th = 2 * np.pi * np.arange(N_DIR) / N_DIR
        pts = np.concatenate([sweep(np.cos(t) * a_hat + np.sin(t) * e_hat, t_star, e_star) for t in th])
        tags = np.repeat(np.arange(N_DIR), len(a_hat))
        tagged = front(pts, tags)
        fronts["pairaug"], _ = front(np.concatenate([pts] + [curves[k] for k in ("E", "A", "T") if k in curves]))
        out["front_pair"] = len(tagged[0])
    for pre, scale in (("", np.array([1.0, 1.0, 1.0])),
                       ("s", np.array([1.0, 1.0 / max(t_star.mean(), 1e-300), 1.0 / max(e_star.mean(), 1e-300)]))):
        ref = s_star * scale
        g_rand, _ = igd_plus(ref, rnd * scale)
        out[f"{pre}gap_random"] = g_rand
        norm = (lambda g: g / g_rand if g_rand > 0 else np.nan)
        for name in singles:
            g, _ = igd_plus(ref, fronts[name] * scale)
            out[f"{pre}gap_{name}"], out[f"n{pre}gap_{name}"] = g, norm(g)
        if with_pair:
            g, arg = igd_plus(ref, tagged[0] * scale)
            dirs = tagged[1][arg]
            out[f"{pre}gap_pair"], out[f"n{pre}gap_pair"] = g, norm(g)
            out[f"{pre}negE_pair"] = float(np.mean(np.sin(th[dirs]) < -1e-12))
            out[f"{pre}negA_pair"] = float(np.mean(np.cos(th[dirs]) < -1e-12))
            ga, _ = igd_plus(ref, fronts["pairaug"] * scale)
            out[f"{pre}gap_pairaug"], out[f"n{pre}gap_pairaug"] = ga, norm(ga)
            best = min(out[f"{pre}gap_{k}"] for k in singles)
            out[f"n{pre}pair_gain"] = norm(best - g)
            out[f"n{pre}pairaug_gain"] = norm(best - ga)
    return out


# ------------------------------------------------------------------------------------------------ driver
def spearman(x, y) -> float:
    """Spearman correlation; NaN if either input is constant."""
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def process(item: dict, loss: str, do_gap: bool) -> dict:
    """The row of one (run, loss): (a) always, (b) if do_gap and the loss and the method allow it."""
    a_hat, e_hat, a_star, regret = arrays(item, loss)
    t_star = a_star + regret
    row = {"n": len(regret), "mean_astar": float(a_star.mean()), "mean_regret": float(regret.mean()),
           "rho_AE": spearman(a_star, regret), "rho_TE": spearman(t_star, regret),
           "sep_naurec_Tstar": SA.normalised_area(t_star, regret), "sep_naurc_Estar": SA.normalised_area(regret, t_star),
           "naurec_E": SA.normalised_area(e_hat, regret), "naurc_E": SA.normalised_area(e_hat, t_star),
           "naurec_A": SA.normalised_area(a_hat, regret), "naurc_A": SA.normalised_area(a_hat, t_star),
           "rho_Ahat_Ehat": spearman(a_hat, e_hat)}
    if loss not in GAP_LOSSES or item["method"] in NO_EPISTEMIC:
        return row
    singles = {"E": e_hat, "A": a_hat}
    if item["method"] not in NO_TOTAL:
        singles["T"] = a_hat + e_hat
    if do_gap:
        row |= pareto_gaps(a_hat, e_hat, a_star, regret, singles, with_pair=True)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=["cifar", "dcic", "appa"])
    ap.add_argument("--appa-tag", default="20261021")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="test run: first k items of this shard")
    ap.add_argument("--only", nargs="*", default=None, help="test run: run names to keep")
    ap.add_argument("--no-gap", action="store_true")
    args = ap.parse_args()
    if not args.out.is_absolute():
        raise SystemExit("--out must be absolute")
    items = []
    for ds in args.datasets:
        items += list(inv_appa(args.appa_tag) if ds == "appa" else INVENTORIES[ds]())
    items = [it for i, it in enumerate(items) if i % args.nshards == args.shard]
    if args.only:
        items = [it for it in items if it["run"] in args.only]
    if args.limit:
        items = items[: args.limit]
    rows, t0, fails = [], time.time(), 0
    for it in items:
        for loss in it["losses"]:
            t1 = time.time()
            try:
                r = process(it, loss, not args.no_gap)
            except Exception as exc:  # noqa: BLE001
                print(f"  FAIL {it['run']}/{loss}: {exc!r}", flush=True)
                fails += 1
                continue
            rows.append({"dataset": it["dataset"], "method": it["method"], "seed": it["seed"], "loss": loss,
                         "run": it["run"], "mfvi_prefix": it["method"] == "bayesian" and it["dataset"] in REAL
                         and not it["run"].startswith("20261021_fk_")} | r)
            print(f"  {it['run']}/{loss}: n={r['n']} rho_AE={r['rho_AE']:.3f} "
                  f"gapE={r.get('ngap_E', float('nan')):.3f} pair={r.get('ngap_pair', float('nan')):.3f} "
                  f"({time.time() - t1:.0f}s)", flush=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} rows, {fails} failed, {time.time() - t0:.0f}s")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
