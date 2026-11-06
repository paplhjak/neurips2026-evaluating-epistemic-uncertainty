"""Active learning on APPA-REAL with every method of the panel; the learners are those of appa_bench2.py.

Protocol: pool = the train split (4,113 images), test = the test split (1,978 images); from n0 = 100 random labeled
images (drawn per seed, the same for every arm) each arm acquires the 100 pool images with the highest score in each of
10 rounds; an acquired image reveals its annotator distribution; the learner is retrained from scratch after every
round. Learner = appa_bench2.fit (the method's upstream implementation and the early-stopped recipe of the static runs,
early stopping on the official validation split; SubEnsemble with MLP heads from the fork checkout, env APPA_FORK=1)
and appa_bench2.outputs for its predictions. HetNet is not a learner here because it has no epistemic estimate.
Arms: random; the method's epistemic (E) and total (T = A + E) estimates of the absolute-loss decomposition; the true
regret E* ("regret"), the true Bayes risk A* ("astar") and the true risk T* = A* + E* ("risk") of the current model,
computed from the pool's annotator distributions. Round 0 is fitted once and shared by the arms; ties in a score are
broken towards the lower pool index.
Per round on the test split: the views of appa_views.py under the absolute loss (mean risk, mean regret, the normalized
selective and generalized areas), computed by appa_al2_decomp_server.py in the fork-of-record env from a run dir written
as appa_bench2.py writes its static runs; the pool's E and A come from the same server.
Writes <out>/<label>_seed<s>/<arm>.json (default out: appa/al2_20261022). Scratch run dirs live in the job's local tmp
and are removed after use.
--train-labels one: the learner is trained and early-stopped on the one-hot lower median of each image's votes (the
first age at which the cumulative vote distribution reaches 1/2, as in appa_bench2_single.py), so an acquired image
reveals its median age; the true quantities of the acquisition arms and the test views keep the annotator distributions
as the reference. Default: dist (annotator distributions).

Run (CPU): PYTHONPATH=$EUEVAL_PROBLY_UPSTREAM/src $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python bridge/appa_al2.py --label L --seed S
"""
from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import appa_bench as AB  # noqa: E402

if os.environ.get("APPA_FORK") == "1":
    AB.VENDOR = eueval_paths.PROBLY_FORK
import appa_bench2 as B2  # noqa: E402
import probly  # noqa: E402

ARMS = ("random", "E", "T", "regret", "astar", "risk")
ORACLE = AB.A / "runs" / "20261005_main_oracle_appa_real_seed0"
SUPPORT = np.arange(101, dtype=np.float64)


def onehot_median(y: np.ndarray) -> np.ndarray:
    """One-hot lower median of each row's vote distribution (as appa_bench2_single.load_feat)."""
    med = (np.cumsum(y, axis=1) >= 0.5 - 1e-6).argmax(axis=1)
    one = np.zeros_like(y)
    one[np.arange(len(y)), med] = 1.0
    return one


def bma(blob: dict, schema: str) -> np.ndarray:
    """appa_views.bma (the predictive mean the decomposition and the views use)."""
    if schema == "logits_nks":
        lg = np.asarray(blob["logits"], np.float64)
        ex = np.exp(lg - lg.max(axis=1, keepdims=True))
        return (ex / ex.sum(axis=1, keepdims=True)).mean(axis=2)
    key = {"evidential_alpha": "alpha", "ddu_probs_density": "probs"}[schema]
    p = np.asarray(blob[key], np.float64)
    return p / p.sum(axis=1, keepdims=True)


def truth_abs(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """appa_views.truth for the absolute loss: (A*, E*) per image for the predictive mean q."""
    med_q = (np.cumsum(q, axis=1) >= 0.5).argmax(axis=1).astype(np.float64)
    med_star = (np.cumsum(p, axis=1) >= 0.5).argmax(axis=1).astype(np.float64)
    s = SUPPORT[None, :]
    a_star = (p * np.abs(s - med_star[:, None])).sum(1)
    regret = (p * (np.abs(s - med_q[:, None]) - np.abs(s - med_star[:, None]))).sum(1)
    return a_star, np.maximum(regret, 0.0)


class Server:
    def __init__(self):
        a = AB.A
        env = {**os.environ, "PYTHONPATH": f"{a / 'fork' / 'src'}:{a / 'fork'}", "PYTHONDONTWRITEBYTECODE": "1"}
        self.p = subprocess.Popen([str(a / "venv" / "bin" / "python"), str(AB.REB / "bridge" / "appa_al2_decomp_server.py")],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=str(a / "fork"), env=env)

    def ask(self, test: pathlib.Path, pool: pathlib.Path) -> dict:
        self.p.stdin.write(json.dumps({"test": str(test), "pool": str(pool), "oracle": str(ORACLE)}) + "\n")
        self.p.stdin.flush()
        ans = json.loads(self.p.stdout.readline())
        if not ans.get("ok"):
            raise RuntimeError(f"decomposition server: {ans.get('error')}")
        return ans


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, choices=sorted(set(B2.METHODS) - {"het_net"}))   # HetNet: no epistemic estimate
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--n0", type=int, default=100)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--max-epochs", type=int, default=B2.MAX_EPOCHS, help="smoke tests only")
    ap.add_argument("--out", type=pathlib.Path, default=AB.A / "al2_20261022")
    ap.add_argument("--train-labels", default="dist", choices=("dist", "one"))
    a = ap.parse_args()
    fork = "probly_fork_cr" in str(pathlib.Path(probly.__file__).resolve())
    if fork != (os.environ.get("APPA_FORK") == "1"):
        raise SystemExit(f"probly from {probly.__file__} but APPA_FORK={os.environ.get('APPA_FORK')}")
    B2.MAX_EPOCHS = a.max_epochs
    import torch  # noqa: PLC0415
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    label, seed = a.label, a.seed
    bench, schema, S, base_p, over = B2.METHODS[label]
    xtr, ytr = AB.load_feat(AB.A / "feat" / "train.npz")
    xva, yva = AB.load_feat(AB.A / "feat" / "valid.npz")
    xte, _ = AB.load_feat(AB.A / "feat" / "test.npz")
    p_pool = np.asarray(ytr, np.float64) / np.asarray(ytr, np.float64).sum(1, keepdims=True)   # the reference, both modes
    ytr_fit, yva_fit = (onehot_median(ytr), onehot_median(yva)) if a.train_labels == "one" else (ytr, yva)
    n_pool = len(xtr)
    init = np.sort(np.random.default_rng(10_000 + seed).choice(n_pool, size=a.n0, replace=False))   # shared by the arms
    random_order = np.random.default_rng(20_000 + seed).permutation(n_pool)
    out_dir = a.out / f"{label}_seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = pathlib.Path(tempfile.mkdtemp(prefix=f"appa_al2_{label}_s{seed}_", dir=os.environ.get("SLURM_TMPDIR") or None))
    commit = subprocess.run(["git", "-C", str(AB.VENDOR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dataset_cfg = yaml.safe_load(AB.CFG.read_text())
    server = Server()

    def write(d: pathlib.Path, pred: dict, cfg) -> None:
        S_eff = int(pred["logits"].shape[2]) if schema == "logits_nks" else None
        method_block = {"name": label, "upstream_method": bench, "output_schema": schema, "n_samples": S_eff,
                        "base_dropout_p": base_p, "params": AB._plain(cfg.method.get("params")) or dict(over),  # noqa: SLF001
                        "train": AB._plain(cfg.method.get("train")), "probly_upstream_commit": commit}  # noqa: SLF001
        AB.write_run(d, pred, {"method": method_block, "dataset": dataset_cfg, "seed": seed,
                               "appa_al2": {"note": "scratch run dir of one active-learning round"}})

    def evaluate(lab: np.ndarray, tag: str) -> tuple[dict, np.ndarray, dict]:
        """Fit on the labeled rows; test views and the pool's scores (E, T and the true quantities)."""
        lab = np.sort(lab)
        t0 = time.time()
        model, cfg, info = B2.fit(label, seed, xtr[lab], ytr_fit[lab], xva, yva_fit)
        unl = np.setdiff1d(np.arange(n_pool), lab)
        dt = scratch / f"20261022_{tag}_{label}_appa_real_seed{seed}"     # appa_views.RUN_RE
        dp = scratch / f"pool_{tag}"
        pred_t = B2.outputs(label, model, xte, seed, "test")
        pred_p = B2.outputs(label, model, xtr[unl], seed, "pool")
        write(dt, pred_t, cfg)
        write(dp, pred_p, cfg)
        ans = server.ask(dt, dp)
        e, a_ = np.asarray(ans["pool_E"]), np.asarray(ans["pool_A"])
        a_star, regret = truth_abs(p_pool[unl], bma(pred_p, schema))
        scores = {"E": e, "T": a_ + e, "regret": regret, "astar": a_star, "risk": a_star + regret}
        shutil.rmtree(dt)
        shutil.rmtree(dp)
        views = {k: v for k, v in ans["views"].items() if isinstance(v, (int, float))}
        return views, unl, {**scores, "fit_s": time.time() - t0, "stopping": info.get("stopping")}

    t_all = time.time()
    v0, unl0, s0 = evaluate(init, "r0")
    print(f"[al2] {label} seed{seed} round 0: risk {v0['mean_risk']:.3f} regret {v0['mean_regret']:.3f} ({s0['fit_s']:.0f}s)",
          flush=True)
    for arm in a.arms:
        f = out_dir / f"{arm}.json"
        if f.exists():
            print(f"[al2] {arm}: exists, skip", flush=True)
            continue
        t1 = time.time()
        lab, rounds, scores, unl = init.copy(), [{"round": 0, "n_labelled": int(a.n0), "test": v0}], s0, unl0
        for r in range(1, a.rounds + 1):
            if arm == "random":
                free = set(unl.tolist())
                pick = np.array([i for i in random_order if i in free][: a.batch])
            else:
                order = np.argsort(-np.asarray(scores[arm]), kind="stable")   # unl sorted: ties to the lower index
                pick = unl[order[: a.batch]]
            lab = np.sort(np.concatenate([lab, pick]))
            v, unl, scores = evaluate(lab, f"{arm.lower()}r{r}")
            rounds.append({"round": r, "n_labelled": int(len(lab)), "acquired": pick.tolist(), "test": v})
            print(f"[al2] {label} seed{seed} {arm} round {r}: n={len(lab)} risk {v['mean_risk']:.3f} ({scores['fit_s']:.0f}s)",
                  flush=True)
        rec = {"method": label, "seed": seed, "arm": arm, "n0": a.n0, "batch": a.batch, "init": init.tolist(),
               "rounds": rounds, "wall_s": round(time.time() - t1, 1), "loss": "absolute",
               "learner": "bridge/appa_bench2.fit (upstream probly; SubEnsemble on our fork)", "probly_src": str(pathlib.Path(probly.__file__).parent),
               "train_labels": ("annotator distribution (vote histogram)" if a.train_labels == "dist" else
                                "one label per image: one-hot lower median of the votes (train, valid, acquired)")}
        f.write_text(json.dumps(rec))
        print(f"[al2] {label} seed{seed} {arm}: final risk {rounds[-1]['test']['mean_risk']:.3f} ({time.time() - t1:.0f}s)",
              flush=True)
    server.p.stdin.close()
    server.p.wait(timeout=60)
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"[al2] {label} seed{seed} COMPLETE ({time.time() - t_all:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
