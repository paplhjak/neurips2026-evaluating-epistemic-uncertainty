"""DCIC active learning with the benchmark-native methods (epistemic, total or aleatoric acquisition).

The protocol of al_dcic_experiment.py (500 initial labels plus 500 per round for 8 rounds from the seed's four
non-test folds, the same deterministic initial pool per (dataset, seed), the test fold of the fork's rotation) and
its output layout (<out-root>/<ds>_<arm>_seed<s>_n<init>+<acq>x<rounds>/curve.json with acquisition diagnostics; one
regret run directory <regret-tag>_<ds>_<arm>_seed<s>_r<r> per round under --regret-root for the fork's metric
stages). Every round retrains the benchmark method from the ImageNet weights with dcic_bench.fit_rows (AdamW 3e-4,
100 epochs, patience 20 on 10% of the labeled set, one label per image) and scores the pool through the representer
API:

    <label>_eu : epistemic estimate (MI / K/alpha0 / -log density)
    <label>_tu : total = aleatoric + epistemic (fork decomposition convention)
    <label>_au : aleatoric (expected entropy / entropy of the Dirichlet mean)

Round-0 models are cached per (label, dataset, seed) under <out-root>/shared/ and shared by the arms of the
method. Per-round checkpoints are not kept (disk); the acquired indices are (round<r>_acquired.npy). Since the
learners train on one label per image, the default roots are those of the one-label grid of the own-code arms,
$EUEVAL_WORKDIR/al_dcic_majority/{prod,regret}, with its regret tag 20261005_aldcicmaj (the arm names <label>_eu/_tu
do not collide with the own-code arms).

Benchmark environment:
    PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python dcic_al_bench.py --arm sngp_eu --dataset pig --seed 1
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import al_bench  # noqa: E402
import dcic_bench as db  # noqa: E402
from probly_benchmark import train as bench_train  # noqa: E402

REB = db.REB
REGRET_TAG = "20261005_aldcicmaj"   # majority-label grid tag (al_dcic_aggregate_majority.py, al_dcic_views.py glob it)
AL_DATASETS = ("pig", "mice_bone", "dcic_synthetic", "treeversity_6", "treeversity_1", "turkey", "plankton")
NOTION_KEY = {"eu": "eu", "tu": "tot", "au": "au"}
dseed = db.dseed


def initial_pool(key: str, seed: int, init_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Identical to al_dcic.initial_pool: seeded permutation of the non-test folds."""
    _, train_idx, _ = db.fold_split(key, seed)
    if init_size >= len(train_idx):
        raise ValueError(f"init_size {init_size} >= train pool {len(train_idx)}")
    rng = np.random.default_rng(dseed("aldcic-pool", key, seed))
    perm = rng.permutation(train_idx)
    return np.sort(perm[:init_size]), np.sort(perm[init_size:])


def diagnostics(key: str, acq: np.ndarray, mean_probs_acq: np.ndarray) -> dict:
    """al_dcic.acquisition_diagnostics: true H(p*) and KL(p*||h) of the acquired batch."""
    ps = db._parse_annotations(key)[1][acq]
    h = np.clip(mean_probs_acq.astype(np.float64), 1e-12, None)
    plogp = np.where(ps > 0, ps * np.log(np.clip(ps, 1e-300, None)), 0.0)
    au = -plogp.sum(axis=1)
    ce = -(ps * np.log(h)).sum(axis=1)
    eu = ce - au
    return {"n_acquired": int(len(acq)), "h_pstar_mean": float(au.mean()), "h_pstar_median": float(np.median(au)),
            "kl_pstar_model_mean": float(eu.mean()), "kl_pstar_model_median": float(np.median(eu)),
            "ce_pstar_model_mean": float(ce.mean())}


def train_on(label, key, seed, labeled, epochs, workers, tag):
    rows_tr, rows_va = db.train_val_split(labeled, dseed("dcic-al-val", key, label, seed, tag))
    model, cfg, info = db.fit_rows(label, key, seed, rows_tr, rows_va, epochs, workers, tag=tag)
    return model, cfg, info


def export_round(label, arm, key, seed, rnd, model, test_idx, K, n_labeled, workers, regret_root, regret_tag) -> float:
    payload = db.predict_rows(label, model, key, test_idx, K, seed, f"test-r{rnd}", workers)
    _, _, mean = al_bench.scores_from_payload(payload)
    hard = db._parse_annotations(key)[2][test_idx]
    acc = float((mean.argmax(axis=1) == hard).mean())
    rd = regret_root / f"{regret_tag}_{key}_{arm}_seed{seed}_r{rnd}"
    rd.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rd / "predictions.npz", **payload, indices=np.arange(len(test_idx), dtype=np.int64))
    (rd / "config.yaml").write_text(yaml.safe_dump(
        {"dataset": db.dataset_cfg(key), "method": al_bench.method_cfg_for_fork(label, payload), "seed": int(seed)},
        sort_keys=True))
    (rd / "meta.json").write_text(json.dumps({"built_by": "bridge/dcic_al_bench.py", "strategy": arm, "dataset": key,
                                              "round": rnd, "seed": seed, "n_labeled": int(n_labeled),
                                              "test_accuracy": acc}, indent=1))
    return acc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dataset", required=True, choices=AL_DATASETS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init-size", type=int, default=500)
    ap.add_argument("--acq-size", type=int, default=500)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-root", type=pathlib.Path, default=REB / "al_dcic_majority/prod")
    ap.add_argument("--regret-root", type=pathlib.Path, default=REB / "al_dcic_majority/regret")
    ap.add_argument("--regret-tag", default=REGRET_TAG)
    ap.add_argument("--smoke", action="store_true", help="2 epochs, pool capped, outputs unchanged in layout")
    args = ap.parse_args()
    label, notion = args.arm.rsplit("_", 1)
    if label not in al_bench.METHODS or notion not in NOTION_KEY:
        raise SystemExit(f"bad arm {args.arm}")
    key, seed, W, arm = args.dataset, args.seed, args.num_workers, args.arm
    epochs = 2 if args.smoke else args.epochs
    out = args.out_root / f"{key}_{arm}_seed{seed}_n{args.init_size}+{args.acq_size}x{args.rounds}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    K = db._parse_annotations(key)[3]
    _, _, test_idx = db.fold_split(key, seed)
    labeled, pool = initial_pool(key, seed, args.init_size)
    if args.smoke:
        pool, test_idx = pool[:1500], test_idx
    print(f"=== {arm} {key} seed{seed}: init {len(labeled)} pool {len(pool)} test {len(test_idx)} K={K} ===", flush=True)

    # ---- round 0: shared per (label, dataset, seed) ----------------------
    db.patch_benchmark(key, K)
    cache = args.out_root / "shared" / f"bench_{label}_{key}_round0_seed{seed}_n{args.init_size}.pt"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and not args.smoke:
        model, cfg = al_bench.load_ckpt(cache)
        print(f"round 0: loaded cached {cache.name}", flush=True)
    else:
        model, cfg, _ = train_on(label, key, seed, labeled, epochs, W, "r0")
        if not args.smoke:
            al_bench.save_ckpt(model, cfg, cache, {"round": 0, "seed": seed, "dataset": key, "label": label,
                                                   "n_labeled": int(len(labeled))})
    acc0 = export_round(label, arm, key, seed, 0, model, test_idx, K, len(labeled), W, args.regret_root, args.regret_tag)
    curve = [{"round": 0, "n_labeled": int(len(labeled)), "test_acc": acc0, "wall_s": time.time() - t0}]
    print(f"round 0 ({arm}): acc {acc0:.4f}", flush=True)

    for rnd in range(1, args.rounds + 1):
        t_r = time.time()
        payload = db.predict_rows(label, model, key, pool, K, seed, f"pool-r{rnd}", W)
        scores = al_bench.all_scores(payload)
        score = scores[NOTION_KEY[notion]]
        _, _, mean = al_bench.scores_from_payload(payload)
        if not np.all(np.isfinite(score)):
            raise RuntimeError(f"non-finite {notion} scores at round {rnd}")
        sel = al_bench.top_k_random_ties(score, args.acq_size, dseed("aldcic-bench-ties", arm, key, seed, rnd))
        acq = pool[sel]
        diag = diagnostics(key, acq, mean[sel])
        print(f"    scores r{rnd}: eu mean {scores['eu'].mean():.4f} sd {scores['eu'].std():.4f} | "
              f"tot mean {scores['tot'].mean():.4f} | au mean {scores['au'].mean():.4f} | "
              f"acquired H(p*) {diag['h_pstar_mean']:.3f} KL {diag['kl_pstar_model_mean']:.3f}", flush=True)
        labeled = np.sort(np.concatenate([labeled, acq]))
        pool = np.sort(np.setdiff1d(pool, acq, assume_unique=True))
        del model
        torch.cuda.empty_cache()
        model, cfg, _ = train_on(label, key, seed, labeled, epochs, W, f"r{rnd}")
        np.save(out / f"round{rnd}_acquired.npy", acq)
        acc = export_round(label, arm, key, seed, rnd, model, test_idx, K, len(labeled), W, args.regret_root, args.regret_tag)
        curve.append({"round": rnd, "n_labeled": int(len(labeled)), "test_acc": acc,
                      "wall_s": time.time() - t_r, "acquisition": diag})
        print(f"round {rnd} ({arm}): n={len(labeled)} acc {acc:.4f} ({time.time() - t_r:.0f}s)", flush=True)

    (out / "curve.json").write_text(json.dumps({
        "dataset": key, "strategy": arm, "seed": seed, "init_size": args.init_size, "acq_size": args.acq_size,
        "rounds": args.rounds, "epochs": epochs, "curve": curve, "total_wall_s": time.time() - t0,
        "learner": f"benchmark-native {al_bench.METHODS[label][0]} (bridge/dcic_bench.fit_rows; DCIC recipe, hard labels)",
        "label_mode": "majority", "regret_root": str(args.regret_root), "regret_tag": args.regret_tag,
        "score": {"eu": "epistemic", "tu": "aleatoric + epistemic (fork total)", "au": "aleatoric"}[notion],
        "stopping_rule": "recipe early stop (patience 20 on 10% labeled-subset val), best-val state; per-round "
                         "checkpoints not kept",
        "index_provenance": "fork _DeterministicDCIC ordering (first-appearance image_path order, str-sorted "
                            f"class columns); data root {db.DATA_ROOT}",
        "smoke": bool(args.smoke)}, indent=1))
    print(f"DONE {out} total {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
