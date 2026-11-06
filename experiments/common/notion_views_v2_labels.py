"""Per-run views as notion_views_v2.py, extended by the DCIC label-protocol inventories.

The functions views_from, schema_of, alignment, ce_zo_arrays and run_views and the four inventories of
notion_views_v2.py are repeated here unchanged; the rows of those families are identical.

For each run directory (predictions.npz and decomposition_<loss>.npz) and its oracle run (p_star.npz,
oracle_<loss>.npz), the realized components are computed per test input against the annotator distribution p*:
A* (the Bayes risk of p*), E* (the regret of the run's predictor) and T* = A* + E*, under the log (cross_entropy),
0/1 (zero_one) and Brier losses. Under the log and 0/1 losses the estimates A_hat and E_hat come from
decomposition_<loss>.npz; under the Brier loss the estimates and the realized components are computed from
predictions.npz with brier.py.

Columns per selector s (the estimates E, A, T = A + E and the realized components E_star, A_star, T_star):
  aurec_sel_s, aurc_sel_s           selective regret and risk areas (selective_areas.area, ties averaged)
  naurec_sel_s, naurc_sel_s         n-AuReC and n-AuRC (0 = oracle, 1 = random)
  aurec_selstable_s, aurc_selstable_s  the same areas with ties in test-index order (sensitivity only)
  aurec_s, aurc_s                   generalized areas (probly.evaluation.regret_coverage), normalized as
                                    naurec_gen_s, naurc_gen_s (random = half the full-coverage mean)
  sp_auroc_s                        AUROC of the score for detecting misclassified inputs
and per row: accuracy, n, mean_regret, mean_risk, mean_astar, the oracle areas (*_oracle), tie_frac_E (fraction of
tied values of E) and align: 'equal' when the decomposition stores the oracle's indices, 'positional' when it stores
0..n-1 and the oracle's indices are strictly increasing with the same length (the pairing of the fork's
compute_metrics).

Inventories (--families):
  cifar_static   CIFAR-10H: runs/<date>_wandb_<method>_cifar10h_seed<s>, oracle run
                 20260505_main_oracle_cifar10h_seed0
  cifar_al       the models retrained in the CIFAR-10 active-learning experiment,
                 al/regret/20260725_al_<strategy>_seed<s>_r<round>
  dcic_archive   the own-code DCIC runs of the fork of record (MC Dropout, Ensemble, DDU, Evidential; the newest run
                 directory with a stored decomposition per method, dataset and seed)
  dcic_bench     runs_dcic/20260906_bench_*: post-hoc Laplace and DropConnect and the benchmark-native methods
DCIC runs use the oracle run of their (dataset, seed), 20260504_main_oracle_<dataset>_seed<s>.
Label-protocol inventories (extra column label_mode):
  dcic_labels          runs_dcic_labels/<YYYYMMDD>_lbl_<method>_<soft|hard>_<dataset>_seed<s>: DCIC methods trained on
                       the annotator distribution (soft) or on one label per image (hard)
  dcic_labels_control  the same names under runs_dcic_labels_control/
  dcic_rerun           runs_dcic_rerun_check/20260906_bench_<method>_<dataset>_seed<s>: the benchmark-native methods
                       retrained on one label per image (label_mode hard)

Run (CPU, fork-of-record environment, one SLURM array task per shard; see the .sbatch wrapper):
  python notion_views_v2_labels.py --families dcic_labels --shard i --nshards n --out /abs/shard_i.csv
--out must be an absolute path because the wrapper runs from $EUEVAL_PROBLY_RECORD.
"""
from __future__ import annotations
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)

import argparse
import csv
import pathlib
import re
import sys
import time

import numpy as np

HOME = pathlib.Path.home()
ARCHIVE = eueval_paths.PROBLY_RECORD
REB = eueval_paths.WORKDIR
RUNS_ARCHIVE = ARCHIVE / "experiments/epistemic_eval/runs"
_HERE = pathlib.Path(__file__).resolve().parent
for p in (str(ARCHIVE), str(ARCHIVE / "src"), str(REB / "bridge"), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import selective_areas as SA  # noqa: E402

try:  # generalized areas: probly's functions; the replica in selective_areas where probly is not importable
    from probly.evaluation.regret_coverage import aurc as _gen_aurc, aurec as _gen_aurec  # noqa: E402
except Exception:  # noqa: BLE001
    _gen_aurc = _gen_aurec = SA.generalised_area

DCIC = ("benthic", "dcic_synthetic", "mice_bone", "pig", "plankton", "quality_mri",
        "treeversity_1", "treeversity_6", "turkey")
LOSSES = ("cross_entropy", "zero_one", "brier")
SELECTORS = ("E", "A", "T", "E_star", "A_star", "T_star")


def auroc(neg: np.ndarray, pos: np.ndarray) -> float | None:
    """AUROC of a score with pos as the positive class (Mann-Whitney statistic, ties averaged); None if a class
    is empty."""
    if len(neg) == 0 or len(pos) == 0:
        return None
    from scipy.stats import rankdata  # noqa: PLC0415
    x = np.concatenate([neg, pos]).astype(np.float64)
    r = rankdata(x)
    n_pos, n_neg = len(pos), len(neg)
    return float((r[n_neg:].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def views_from(a_hat, e_hat, h_hat, a_star, regret, p_star) -> dict:
    """All view columns of one (run, loss) from the per-input estimates, the realized components and the predictions
    h_hat (probabilities or labels), with p* giving the reference label (its argmax) for accuracy and sp_auroc."""
    a_hat, e_hat = np.asarray(a_hat, np.float64), np.asarray(e_hat, np.float64)
    a_star, regret = np.asarray(a_star, np.float64), np.asarray(regret, np.float64)
    risk = a_star + regret
    h_hat, p_star = np.asarray(h_hat), np.asarray(p_star)
    pred = h_hat.astype(np.int64) if h_hat.ndim == 1 else h_hat.argmax(axis=1)
    truth = p_star.astype(np.int64) if p_star.ndim == 1 else p_star.argmax(axis=1)
    correct = pred == truth
    mean_reg, mean_risk = float(regret.mean()), float(risk.mean())
    o_reg_sel, o_risk_sel = SA.oracle_area(regret), SA.oracle_area(risk)
    o_reg_gen, o_risk_gen = float(_gen_aurec(regret, regret)), float(_gen_aurc(risk, risk))
    out = {"accuracy": float(correct.mean()), "n": int(len(regret)),
           "mean_regret": mean_reg, "mean_risk": mean_risk, "mean_astar": float(a_star.mean()),
           "aurec_sel_oracle": o_reg_sel, "aurc_sel_oracle": o_risk_sel,
           "aurec_gen_oracle": o_reg_gen, "aurc_gen_oracle": o_risk_gen}
    sel = {"E": e_hat, "A": a_hat, "T": a_hat + e_hat, "E_star": regret, "A_star": a_star, "T_star": risk}
    for name, s in sel.items():
        g_rec, g_rc = float(_gen_aurec(s, regret)), float(_gen_aurc(s, risk))
        a_rec, a_rc = SA.area(s, regret, "average"), SA.area(s, risk, "average")
        out[f"aurec_{name}"] = g_rec
        out[f"aurc_{name}"] = g_rc
        out[f"sp_auroc_{name}"] = auroc(s[correct], s[~correct])
        out[f"aurec_sel_{name}"] = a_rec
        out[f"aurc_sel_{name}"] = a_rc
        out[f"aurec_selstable_{name}"] = SA.area(s, regret, "stable")
        out[f"aurc_selstable_{name}"] = SA.area(s, risk, "stable")
        out[f"naurec_sel_{name}"] = SA.normalise(a_rec, o_reg_sel, mean_reg)
        out[f"naurc_sel_{name}"] = SA.normalise(a_rc, o_risk_sel, mean_risk)
        out[f"naurec_gen_{name}"] = SA.normalise(g_rec, o_reg_gen, 0.5 * mean_reg)
        out[f"naurc_gen_{name}"] = SA.normalise(g_rc, o_risk_gen, 0.5 * mean_risk)
    out["tie_frac_E"] = float(1.0 - len(np.unique(e_hat)) / len(e_hat))
    return out


def schema_of(pred_files: list[str]) -> str:
    """Prediction schema of predictions.npz: logits (N, K, S), Dirichlet parameters alpha, or DDU probabilities."""
    if "logits" in pred_files:
        return "logits_nks"
    if "alpha" in pred_files:
        return "evidential_alpha"
    if "probs" in pred_files:
        return "ddu_probs_density"
    raise ValueError(pred_files)


def alignment(dec_idx, orc_idx, pz_idx) -> str:
    """'equal' or 'positional' (see the module docstring); raises if the rows cannot be paired."""
    dec_idx, orc_idx, pz_idx = (np.asarray(x) for x in (dec_idx, orc_idx, pz_idx))
    if not np.array_equal(orc_idx, pz_idx):
        raise RuntimeError("oracle and p_star indices differ")
    if np.array_equal(dec_idx, orc_idx):
        return "equal"
    n = len(orc_idx)
    if len(dec_idx) == n and np.array_equal(dec_idx, np.arange(n)) and np.all(np.diff(orc_idx) > 0):
        return "positional"
    raise RuntimeError("decomposition indices do not match the oracle (neither equal nor positional)")


def ce_zo_arrays(loss: str, h_hat, p_star):
    """Per-input A* and E* under the log and 0/1 losses for the predictions h_hat.

    Log: A* = H(p*), E* = CE(p*, h_hat) - H(p*) = KL(p* || h_hat), clipped at 0 (h_hat clipped at 1e-12 and
    renormalized). 0/1: A* = 1 - max_k p*_k, E* = max_k p*_k - p*[argmax h_hat].
    """
    if loss == "cross_entropy":
        h = np.clip(np.asarray(h_hat, np.float64), 1e-12, None)
        h = h / h.sum(1, keepdims=True)
        a_star = -(np.where(p_star > 0, p_star * np.log(np.clip(p_star, 1e-300, None)), 0.0)).sum(1)
        risk = -(p_star * np.log(h)).sum(1)
        return a_star, np.maximum(risk - a_star, 0.0)
    h_hat = np.asarray(h_hat)
    pred = h_hat.astype(np.int64) if h_hat.ndim == 1 else h_hat.argmax(axis=1)
    p_pred = p_star[np.arange(len(pred)), pred]
    return 1.0 - p_star.max(axis=1), p_star.max(axis=1) - p_pred


def run_views(run_dir: pathlib.Path, oracle_run: pathlib.Path, losses=LOSSES) -> dict[str, dict]:
    """{loss: views} of one run for every loss whose inputs exist."""
    out = {}
    pz = np.load(oracle_run / "p_star.npz")
    p_star = np.asarray(pz["p_star"], dtype=np.float64)
    p_star = p_star / p_star.sum(1, keepdims=True)
    for loss in losses:
        if loss in ("cross_entropy", "zero_one"):
            dec_f, orc_f = run_dir / f"decomposition_{loss}.npz", oracle_run / f"oracle_{loss}.npz"
            if not (dec_f.exists() and orc_f.exists()):
                continue
            dec, orc = np.load(dec_f), np.load(orc_f)
            align = alignment(dec["indices"], orc["indices"], pz["indices"])
            a_star, regret = ce_zo_arrays(loss, dec["H_hat"], p_star)
            v = views_from(dec["A_hat"], dec["E_hat"], dec["H_hat"], a_star, regret, p_star)
        else:
            import brier as _brier  # noqa: PLC0415
            pf = run_dir / "predictions.npz"
            if not pf.exists():
                continue
            blob = np.load(pf, allow_pickle=False)
            preds = {k: blob[k] for k in blob.files if k != "indices"}
            schema = schema_of(blob.files)
            if blob["indices"].shape[0] != p_star.shape[0]:
                raise RuntimeError(f"{run_dir.name}/brier: n mismatch vs p_star")
            align = alignment(blob["indices"], pz["indices"], pz["indices"])
            a_hat, e_hat = _brier.brier_decomposition(preds, schema)
            bma = np.asarray(_brier.brier_bma(preds, schema), dtype=np.float64)
            regret = np.asarray(_brier.brier_regret_f64(p_star, bma), dtype=np.float64)
            a_star = np.asarray(_brier.brier_a_star_f64(p_star), dtype=np.float64)
            v = views_from(a_hat, e_hat, bma, a_star, regret, p_star)
        v["align"] = align
        out[loss] = v
    return out


# ---------------------------------------------------------------- inventories
def inv_cifar_static():
    orc = RUNS_ARCHIVE / "20260505_main_oracle_cifar10h_seed0"
    for d in sorted((REB / "runs").iterdir()):
        m = re.match(r"^(\d{8})_wandb_(.+)_cifar10h_seed(\d+)$", d.name)
        if not m or "__smoke" in d.name or m.group(2) in ("swag_swa", "sgd_ctl"):
            continue
        yield {"family": "cifar_static", "run": d.name, "method": m.group(2), "dataset": "cifar10h",
               "seed": int(m.group(3)), "round": None, "dir": d, "oracle": orc}


def inv_cifar_al():
    orc = RUNS_ARCHIVE / "20260505_main_oracle_cifar10h_seed0"
    for d in sorted((REB / "al/regret").glob("20260725_al_*")):
        m = re.match(r"^20260725_al_(.+)_seed(\d+)_r(\d+)$", d.name)
        if not m:
            continue
        yield {"family": "cifar_al", "run": d.name, "method": m.group(1), "dataset": "cifar10h",
               "seed": int(m.group(2)), "round": int(m.group(3)), "dir": d, "oracle": orc}


def inv_dcic_archive():
    for ds in DCIC:
        for method in ("mc_dropout", "ensemble", "ddu", "evidential"):
            for seed in range(5):
                cands = [c for c in sorted(RUNS_ARCHIVE.glob(f"*_main_{method}_{ds}_seed{seed}"))
                         if (c / "decomposition_cross_entropy.npz").exists()]
                if not cands:
                    continue
                yield {"family": "dcic_archive", "run": cands[-1].name, "method": method, "dataset": ds,
                       "seed": seed, "round": None, "dir": cands[-1],
                       "oracle": RUNS_ARCHIVE / f"20260504_main_oracle_{ds}_seed{seed}"}


def inv_dcic_bench():
    root = REB / "runs_dcic"
    if not root.exists():
        return
    for d in sorted(root.glob("20260906_bench_*")):
        m = re.match(r"^20260906_bench_(.+)_(" + "|".join(DCIC) + r")_seed(\d+)$", d.name)
        if not m or not (d / "decomposition_cross_entropy.npz").exists():
            continue
        yield {"family": "dcic_bench", "run": d.name, "method": m.group(1), "dataset": m.group(2),
               "seed": int(m.group(3)), "round": None, "dir": d,
               "oracle": RUNS_ARCHIVE / f"20260504_main_oracle_{m.group(2)}_seed{m.group(3)}"}


LABEL_METHODS = ("ensemble", "evidential", "ddu", "mc_dropout", "dropconnect", "laplace", "sngp", "het_net",
                 "bayesian", "postnet", "natpn", "mc_dropout_p05", "dropconnect_p05", "subensemble", "batchensemble")


def inv_dcic_labels(root_name: str = "runs_dcic_labels", family: str = "dcic_labels"):
    """Newest run per (method, mode, dataset, seed) with a stored decomposition; its config.yaml must state the same
    train_labels as its name. Runs built by dcic_fork_labels.py are used only once their check.json exists. Same
    per-(dataset, seed) oracle run as dcic_archive and dcic_bench. Base networks (<date>_lbl_basecls_...) do not
    match the pattern and are skipped."""
    import yaml  # noqa: PLC0415
    root = REB / root_name
    if not root.exists():
        return
    pat = re.compile(r"^(\d{8})_lbl_(" + "|".join(sorted(LABEL_METHODS, key=len, reverse=True)) + r")_(soft|hard)_("
                     + "|".join(DCIC) + r")_seed(\d+)$")
    newest = {}
    for d in sorted(root.glob("*_lbl_*")):  # sorted by date prefix: a later run replaces an earlier one
        m = pat.match(d.name)
        if m and (d / "decomposition_cross_entropy.npz").exists():
            newest[(m.group(2), m.group(3), m.group(4), int(m.group(5)))] = d
    for (method, mode, ds, seed), d in sorted(newest.items()):
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        got = cfg.get("train_labels")
        if got != mode:
            raise SystemExit(f"{d.name}: config.yaml train_labels={got!r} but the name says {mode}")
        if cfg.get("built_by") == "bridge/dcic_fork_labels.py" and not (d / "check.json").exists():
            print(f"  SKIP {d.name}: no check.json (run unfinished or failed its check)", flush=True)
            continue
        yield {"family": family, "run": d.name, "method": method, "label_mode": mode, "dataset": ds,
               "seed": seed, "round": None, "dir": d,
               "oracle": RUNS_ARCHIVE / f"20260504_main_oracle_{ds}_seed{seed}"}


def inv_dcic_labels_control():
    yield from inv_dcic_labels("runs_dcic_labels_control", "dcic_labels_control")


def inv_dcic_rerun():
    """The benchmark-native methods retrained on one label per image (dcic_bench.py), in runs_dcic_rerun_check/."""
    root = REB / "runs_dcic_rerun_check"
    if not root.exists():
        return
    for d in sorted(root.glob("20260906_bench_*")):
        m = re.match(r"^20260906_bench_(.+)_(" + "|".join(DCIC) + r")_seed(\d+)$", d.name)
        if not m or not (d / "decomposition_cross_entropy.npz").exists():
            continue
        yield {"family": "dcic_rerun", "run": d.name, "method": m.group(1), "label_mode": "hard",
               "dataset": m.group(2), "seed": int(m.group(3)), "round": None, "dir": d,
               "oracle": RUNS_ARCHIVE / f"20260504_main_oracle_{m.group(2)}_seed{m.group(3)}"}


INVENTORIES = {"cifar_static": inv_cifar_static, "cifar_al": inv_cifar_al,
               "dcic_archive": inv_dcic_archive, "dcic_bench": inv_dcic_bench, "dcic_labels": inv_dcic_labels,
               "dcic_labels_control": inv_dcic_labels_control, "dcic_rerun": inv_dcic_rerun}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--families", nargs="*", default=list(INVENTORIES))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()
    if not args.out.is_absolute():
        raise SystemExit("--out must be absolute")
    items = [it for fam in args.families for it in INVENTORIES[fam]()]
    items = [it for i, it in enumerate(items) if i % args.nshards == args.shard]
    rows, t0, fails = [], time.time(), 0
    for n_done, item in enumerate(items, 1):
        try:
            vs = run_views(item["dir"], item["oracle"])
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL {item['run']}: {exc!r}", flush=True)
            fails += 1
            continue
        ids = {k: item[k] for k in ("family", "run", "method", "dataset", "seed", "round")}
        if "label_mode" in item:  # label-protocol families only; the other families keep the columns of notion_views_v2
            ids["label_mode"] = item["label_mode"]
        for loss, v in vs.items():
            rows.append(ids | {"loss": loss} | v)
        if n_done % 50 == 0:
            print(f"  {n_done}/{len(items)} runs ({time.time() - t0:.0f}s)", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("family", "run", "method", "dataset",
                  "seed", "round", "loss", "align", "label_mode"), k))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}: {len(rows)} rows from {len(items) - fails} runs, {fails} failed, "
          f"{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
