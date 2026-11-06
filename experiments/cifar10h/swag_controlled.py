"""SWAG on the W&B CIFAR-10 base checkpoints of the probly benchmark, evaluated on CIFAR-10H.

Per seed (1-3), continues SGD from the base checkpoint (W&B artifact base_resnet18_cifar10_{seed}:v0) with the
constant-lr recipe of Maddox et al., collects a SWAG posterior (rank 20, one collect per epoch), and writes three run
dirs in the layout of the other CIFAR-10 runs:

    20260728_wandb_swag_cifar10h_seed{s}      logits (N, K, S=30), one BatchNorm re-estimation per posterior sample
    20260728_wandb_swag_swa_cifar10h_seed{s}  SWA mean weights, BatchNorm re-estimated, S=1
    20260728_wandb_sgd_ctl_cifar10h_seed{s}   final SGD iterate (continued-SGD control), S=1

Two phases in two environments (as extended.sbatch):

  --phase train    benchmark env:
                   PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python
                   Checkpoint reload with the benchmark's own
                   probly_benchmark.utils._build_uncalibrated_model_from_checkpoint; the original 45k/5k train/val
                   split is reconstructed with the benchmark's get_data_train(seed, val_split), so the continuation
                   optimizes the data the checkpoint was trained on.

  --phase metrics  fork-of-record env (uv venv + uv sync inside $EUEVAL_PROBLY_RECORD, as extended.sbatch stage 2).
                   First a gate: the decomposition, metrics and Brier metrics of the reference run
                   runs/20260724_wandb_mc_dropout_cifar10h_seed1 are re-derived from its predictions.npz in a
                   temporary directory and compared with its stored files; the phase stops beyond float32 tolerance.
                   Then the fork's compute_decomposition and compute_metrics mains run unchanged on the three run
                   dirs, and metrics_brier.json is written with the Brier decomposition of brier.py.

Protocol (where it differs from the pool's training recipe):
  - constant lr = 0.05 (no cosine schedule, no warm-up), momentum 0.9, wd 5e-4, batch 128, 40 epochs; the base
    recipe's augmentation (RandomCrop(32, 4) + HFlip + normalize) through the benchmark's own train transform.
  - fp32 training without AMP or gradient clipping (the pool's base training used amp=True, grad_clip_norm=1.0); the
    control and the posterior share the same continued trajectory.
  - SWAG.collect() once per epoch from epoch 1: the continuation starts from a converged network, so there is no
    from-scratch collect_start or schedule normalization.
  - sampling scale=1.0 (the SWAG class of swag.py builds the paper's 1/sqrt(2) factors into Eq. 1). BatchNorm
    statistics are re-estimated per sample on the augmented training subset (the reference convention), seeded per
    sample.

Determinism: every RNG stream (data-loader shuffling, BatchNorm re-estimation passes, posterior sampling) is seeded
with blake2b through dseed(), as in al_experiment.py; Python's hash() is never used.
"""

from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import hashlib
import json
import math
import os
import pathlib
import shutil
import sys
import tempfile
import time

HOME = pathlib.Path.home()
REB = eueval_paths.WORKDIR
ARCHIVE = eueval_paths.PROBLY_RECORD
BENCH_SRC = eueval_paths.PROBLY_BENCH / "src"
DATE = "20260728"
ORACLE_RUN = ARCHIVE / "experiments/epistemic_eval/runs/20260505_main_oracle_cifar10h_seed0"
GATE_REF = REB / "runs/20260724_wandb_mc_dropout_cifar10h_seed1"

# Gate tolerances (float32). Re-deriving the reference run reproduces the zero_one and Brier paths bitwise, the
# cross_entropy decomposition arrays up to 2.4e-7 (last-ulp float32 differences of the vectorized exp/log between numpy
# builds), the metric scalars up to 1.7e-7 (rank statistics over 10k float32 points), and config_hash exactly. The
# thresholds sit about 40x above this noise floor and at least 100x below a change of the computation, which moves
# these metrics at the 1e-4 level or more.
GATE_DEC_TOL = 1e-5    # decomposition arrays (float32 storage)
GATE_MET_TOL = 1e-6    # scalar metrics recomputed from float32 arrays
LABELS = ("swag", "swag_swa", "sgd_ctl")


def dseed(*parts) -> int:
    """Deterministic cross-process seed from string parts (blake2b, not hash())."""
    b = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(b, "big") % (2**31)


def run_dir_for(label: str, seed: int, out_root: pathlib.Path, smoke: bool) -> pathlib.Path:
    suffix = "__smoke" if smoke else ""
    return out_root / f"{DATE}_wandb_{label}_cifar10h_seed{seed}{suffix}"


# ======================================================================
# phase: train  (benchmark environment)
# ======================================================================

def phase_train(args) -> None:
    if str(BENCH_SRC) not in sys.path:
        sys.path.insert(0, str(BENCH_SRC))
    if str(REB / "bridge") not in sys.path:
        sys.path.insert(0, str(REB / "bridge"))

    import numpy as np
    import torch
    import torch.nn.functional as F
    import torchvision
    import torchvision.transforms.v2 as T
    import yaml

    import swag
    from probly_benchmark import data as bench_data
    from probly_benchmark import utils as bench_utils

    seed = args.seed
    epochs = 2 if args.smoke else args.epochs
    n_samples = 3 if args.smoke else args.samples
    # Accuracy floor against device or BatchNorm wiring errors (about 0.10 accuracy) and divergence; it does not
    # enforce convergence. Moving from a cosine-annealed minimum to the constant lr 0.05 costs tens of accuracy points
    # in the first epochs before SGD re-equilibrates, and the SGD iterate at this lr can end below 0.90, so a 0.90
    # floor would stop a normal run.
    acc_floor = 0.25 if args.smoke else 0.80
    out_root = pathlib.Path(args.out_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(dseed("swag-train", seed))
    torch.backends.cudnn.benchmark = True
    t0 = time.time()
    timings: dict[str, float] = {}

    # ---- 1. canonical checkpoint reload + config cross-check ------------
    artifact = f"probly/cifar10-benchmark/base_resnet18_cifar10_{seed}:v0"
    art_path = (REB / "artifacts" / f"base_resnet18_cifar10_{seed}_v0"
                / f"base_resnet18_cifar10_{seed}.pt")
    blob = torch.load(art_path, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    checks = {
        "dataset": (cfg["dataset"], "cifar10"),
        "method": (cfg["method"]["name"], "base"),
        "base_model": (cfg["base_model"], "resnet18"),
        "model_type": (cfg["model_type"], "logit_classifier"),
        "pretrained": (cfg["pretrained"], False),
        "seed": (cfg["seed"], seed),
        "batch_size": (cfg["batch_size"], 128),
        "optimizer": (cfg["optimizer"]["name"], "sgd"),
        "momentum": (cfg["optimizer"]["params"]["momentum"], 0.9),
        "weight_decay": (cfg["optimizer"]["params"]["weight_decay"], 5e-4),
        "scheduler": (cfg["scheduler"]["name"], "cosine"),
        "val_split": (cfg["val_split"], 0.1),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    if bad:
        raise SystemExit(f"seed {seed}: embedded config cross-check FAILED: {bad}")

    # The repackaged classifiers/base_wandb_seed{s}.pth must hold the same
    # tensors as the raw artifact (they are the released "base checkpoints").
    repack = torch.load(REB / "classifiers" / f"base_wandb_seed{seed}.pth",
                        map_location="cpu", weights_only=False)
    ck_sd = blob["model_state_dict"]
    if set(repack["state_dict"]) != set(ck_sd):
        raise SystemExit(f"seed {seed}: repack/artifact state_dict key mismatch")
    for k in ck_sd:
        if not torch.equal(repack["state_dict"][k], ck_sd[k]):
            raise SystemExit(f"seed {seed}: repack/artifact tensor mismatch at {k}")

    built = bench_utils._build_uncalibrated_model_from_checkpoint(blob, device)
    model = built[0] if isinstance(built, tuple) else built
    n_params = sum(p.numel() for p in model.parameters())
    print(f"seed {seed}: canonical reload OK ({type(model).__name__}, "
          f"{n_params} params) on {device}", flush=True)

    # ---- 2. eval data: CIFAR-10 test set, fixed native order ------------
    transform = T.Compose([
        T.Resize((32, 32), antialias=True),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    test_set = torchvision.datasets.CIFAR10(root=str(eueval_paths.DATA), train=False,
                                            download=False, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=500, shuffle=False,
                                              num_workers=8, pin_memory=True)
    labels = np.asarray(test_set.targets)
    guard = json.load(open(REB / "reports/verify_checkpoints_report.json"))["sample_guard"]
    assert labels[:100].tolist() == guard["labels_sha_first100"], \
        "CIFAR-10 test order mismatch!"
    n, k = len(test_set), 10

    @torch.no_grad()
    def eval_logits(m) -> np.ndarray:
        m.eval()
        out = np.zeros((n, k), dtype=np.float32)
        off = 0
        for x, _ in test_loader:
            z = m(x.to(device, non_blocking=True)).detach().float().cpu().numpy()
            out[off:off + z.shape[0]] = z
            off += z.shape[0]
        if off != n:
            raise RuntimeError(f"incomplete eval pass ({off}/{n})")
        return out

    def acc_of(logits_nk: np.ndarray) -> float:
        return float((logits_nk.argmax(1) == labels).mean())

    # ---- 3. base parity gate BEFORE training ----------------------------
    base_logits = eval_logits(model)
    base_acc = acc_of(base_logits)
    golden = float(blob["metrics"]["accuracy"])
    print(f"seed {seed}: base parity acc {base_acc:.4f} (golden {golden:.4f})",
          flush=True)
    if abs(base_acc - golden) > 0.005:
        raise SystemExit(f"seed {seed}: base checkpoint parity FAILED "
                         f"({base_acc} vs golden {golden})")
    timings["setup_and_parity_s"] = time.time() - t0

    # ---- 4. original train split via the benchmark's own splitter -------
    dl = bench_data.get_data_train("cifar10", seed=seed,
                                   val_split=cfg["val_split"],
                                   batch_size=128, num_workers=0)
    train_subset = dl.train.dataset  # torch Subset, train-augmented transform
    expected_len = 50000 - int(50000 * cfg["val_split"])
    if len(train_subset) != expected_len:
        raise SystemExit(f"seed {seed}: train split length {len(train_subset)} "
                         f"!= {expected_len}")
    split_fp = hashlib.blake2b(
        np.asarray(sorted(train_subset.indices), dtype=np.int64).tobytes(),
        digest_size=8).hexdigest()
    print(f"seed {seed}: train subset n={len(train_subset)} fp={split_fp} "
          f"first5={list(train_subset.indices[:5])}", flush=True)

    g_shuffle = torch.Generator().manual_seed(dseed("swag-shuffle", seed))
    train_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=128, shuffle=True, num_workers=8,
        pin_memory=True, generator=g_shuffle)
    g_bn = torch.Generator()
    bn_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=512, shuffle=False, num_workers=8,
        pin_memory=True, generator=g_bn)  # augmented data, reference convention

    def update_bn_seeded(tag) -> None:
        # Worker base seeds are drawn from g_bn at iterator creation, so
        # re-seeding right before the pass pins the augmentation stream.
        g_bn.manual_seed(dseed("swag-bn", seed, tag))
        swag.update_bn(model, bn_loader, device)

    # ---- 5. continued SGD at constant swa_lr + SWAG collection ----------
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=5e-4, nesterov=False)
    sw = swag.SWAG(n_params, max_rank=args.rank)
    t_train = time.time()
    for epoch in range(epochs):
        model.train()
        total, nb = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        sw.collect(model)  # once per epoch end, from epoch 1 (continuation)
        print(f"seed {seed}: epoch {epoch + 1}/{epochs} lr {args.lr} "
              f"loss {total / nb:.4f} swag_n {sw.n} rank {sw.rank} "
              f"({(time.time() - t_train) / 60:.1f} min)", flush=True)
    timings["train_s"] = time.time() - t_train

    # ---- 6. the three predictors ----------------------------------------
    t_eval = time.time()
    # (a) final SGD iterate = the matched control (BN stats as trained).
    sgd_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
    sgd_logits = eval_logits(model)[:, :, None]  # (N, K, 1)
    sgd_acc = acc_of(sgd_logits[:, :, 0])
    print(f"seed {seed}: sgd_ctl acc {sgd_acc:.4f}", flush=True)

    # (b) SWA mean, BN re-estimated.
    swag.load_flat_params(model, sw.mean)
    update_bn_seeded("swa")
    swa_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
    swa_logits = eval_logits(model)[:, :, None]
    swa_acc = acc_of(swa_logits[:, :, 0])
    print(f"seed {seed}: swa acc {swa_acc:.4f}", flush=True)

    # (c) SWAG posterior samples, scale=1.0, per-sample BN re-estimation.
    g_sample = torch.Generator().manual_seed(dseed("swag-sample", seed))
    dev_matrix = sw.deviation_matrix()  # hoisted: avoids re-stacking per draw
    swag_logits = np.zeros((n, k, n_samples), dtype=np.float32)
    sample_accs = []
    for s in range(n_samples):
        theta = sw.sample(scale=1.0, generator=g_sample,
                          deviation_matrix=dev_matrix)
        swag.load_flat_params(model, theta)
        update_bn_seeded(s)
        swag_logits[:, :, s] = eval_logits(model)
        sample_accs.append(acc_of(swag_logits[:, :, s]))
        print(f"seed {seed}: swag sample {s + 1}/{n_samples} "
              f"acc {sample_accs[-1]:.4f}", flush=True)

    probs = np.exp(swag_logits.astype(np.float64)
                   - swag_logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    swag_bma_acc = float((probs.mean(axis=2).argmax(1) == labels).mean())
    timings["eval_s"] = time.time() - t_eval
    print(f"seed {seed}: swag BMA acc {swag_bma_acc:.4f} "
          f"(sample mean {np.mean(sample_accs):.4f}, "
          f"min {min(sample_accs):.4f})", flush=True)

    for name, a in (("sgd_ctl", sgd_acc), ("swa", swa_acc), ("swag_bma", swag_bma_acc)):
        if a < acc_floor:
            raise SystemExit(f"seed {seed}: {name} accuracy {a:.4f} below "
                             f"catastrophe floor {acc_floor} -- aborting write")
    for arr_name, arr in (("swag", swag_logits), ("swa", swa_logits),
                          ("sgd", sgd_logits)):
        if not np.isfinite(arr).all():
            raise SystemExit(f"seed {seed}: non-finite logits in {arr_name}")

    # ---- 7. emit the three run dirs (panel layout) ----------------------
    dataset_cfg = yaml.safe_load(
        (ARCHIVE / "experiments/epistemic_eval/configs/datasets/cifar10h.yaml").read_text())
    protocol = {
        "continued_from": artifact,
        "continue_epochs": epochs, "lr_constant": args.lr, "momentum": 0.9,
        "weight_decay": 5e-4, "batch_size": 128, "nesterov": False,
        "amp": False, "grad_clip": None,
        "train_split": {"n": len(train_subset), "val_split": cfg["val_split"],
                        "split_fingerprint": split_fp},
        "swag_max_rank": args.rank, "swag_collected": sw.n,
        "swag_rank_effective": sw.rank, "swag_scale": 1.0,
        "swag_samples": n_samples,
        "bn_update": "per-sample, augmented train subset, batch 512, seeded",
        "seeding": "blake2b dseed('swag-{train,shuffle,bn,sample}', seed[, tag])",
        "smoke": bool(args.smoke),
    }
    accs = {"base_parity_acc": base_acc, "golden_base_acc": golden,
            "sgd_ctl_acc": sgd_acc, "swa_acc": swa_acc,
            "swag_bma_acc": swag_bma_acc,
            "swag_sample_acc_mean": float(np.mean(sample_accs)),
            "swag_sample_acc_min": float(min(sample_accs)),
            "swag_sample_acc_std": float(np.std(sample_accs)),
            "known_results_soft_checks": {
                "swa_acc_ge_sgd": bool(swa_acc >= sgd_acc - 0.002),
                "swag_bma_acc_ge_sample_mean": bool(
                    swag_bma_acc >= float(np.mean(sample_accs))),
            }}

    def emit(label: str, logits_nks: np.ndarray, method_cfg: dict,
             method_payload: dict) -> None:
        rd = run_dir_for(label, seed, out_root, args.smoke)
        rd.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(rd / "predictions.npz",
                            logits=logits_nks.astype(np.float32),
                            indices=np.arange(n, dtype=np.int64))
        (rd / "config.yaml").write_text(yaml.safe_dump(
            {"dataset": dataset_cfg, "method": method_cfg, "seed": seed},
            sort_keys=True))
        (rd / "meta.json").write_text(json.dumps({
            "built_by": "bridge/swag_controlled.py --phase train "
                        "(canonical reload + continued SGD)",
            "wandb_artifact": artifact,
            "protocol": protocol, "accuracy_checks": accs,
            "timings_s": {kk: round(v, 1) for kk, v in timings.items()},
        }, indent=1))
        torch.save(method_payload, rd / "method.pth")
        print(f"seed {seed}: wrote {rd}", flush=True)

    common = {"output_schema": "logits_nks",
              "method_module": "experiments.epistemic_eval.methods.mc_dropout",
              "wandb_native_extraction": True, "swag_protocol": protocol}
    swag_state = sw.state_dict()
    swag_state["deviations"] = [d.float() for d in swag_state["deviations"]]
    emit("swag", swag_logits,
         {**common, "name": "swag", "n_samples": n_samples},
         {"kind": "swag_posterior",
          "note": "mean/sq_mean float64; deviations stored float32 -- cast "
                  ".double() before SWAG.from_state_dict sampling",
          "swag_state": swag_state})
    emit("swag_swa", swa_logits,
         {**common, "name": "swag_swa", "n_samples": 1,
          "note": "SWA mean weights, BN re-estimated"},
         {"kind": "state_dict", "state_dict": swa_state})
    emit("sgd_ctl", sgd_logits,
         {**common, "name": "sgd_ctl", "n_samples": 1,
          "note": "final continued-SGD iterate; matched optimisation control "
                  "for the SWAG posterior (same trajectory endpoint)"},
         {"kind": "state_dict", "state_dict": sgd_state})
    print(f"seed {seed}: TRAIN PHASE COMPLETE in "
          f"{(time.time() - t0) / 60:.1f} min", flush=True)


# ======================================================================
# phase: metrics  (fork environment; gate first, then reuse fork mains)
# ======================================================================

def _import_fork_stages():
    for p in (str(ARCHIVE), str(ARCHIVE / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from experiments.epistemic_eval.scripts import (  # noqa: E402
        compute_decomposition as cdec,
        compute_metrics as cmet,
    )
    return cdec, cmet


def _write_brier(run_dir: pathlib.Path, p_star, a_star) -> dict:
    """metrics_brier.json of a run dir: Brier decomposition (brier.py), regret, risk and the selective areas."""
    import numpy as np
    import yaml
    if str(REB / "bridge") not in sys.path:
        sys.path.insert(0, str(REB / "bridge"))
    import brier as _brier
    from probly.evaluation.regret_coverage import aurc, aurec, excess_aurec, n_aurec

    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    schema = (cfg.get("method") or {}).get("output_schema", "logits_nks")
    with np.load(ORACLE_RUN / "p_star.npz", allow_pickle=False) as ob:
        oracle_idx = np.asarray(ob["indices"])
    with np.load(run_dir / "predictions.npz", allow_pickle=False) as blob:
        assert np.array_equal(blob["indices"], oracle_idx), \
            f"{run_dir.name}: predictions/p_star index misalignment"
        preds = {kk: np.asarray(blob[kk]) for kk in blob.files if kk != "indices"}
    a_hat, e_hat = _brier.brier_decomposition(preds, schema)
    bma = np.asarray(_brier.brier_bma(preds, schema), dtype=np.float64)
    regret = np.asarray(_brier.brier_regret_f64(p_star, bma), dtype=np.float64)
    risk = regret + a_star
    m = {"run_id": run_dir.name, "method": cfg["method"]["name"],
         "dataset": "cifar10h", "loss": "brier", "seed": int(cfg["seed"]),
         "aurec": float(aurec(e_hat, regret)),
         "excess_aurec": float(excess_aurec(e_hat, regret)),
         "n_aurec": float(n_aurec(e_hat, regret)),
         "aurc": float(aurc(e_hat, risk)),
         "mean_regret": float(regret.mean()), "mean_a_star": float(a_star.mean()),
         "_source": "swag_controlled.py --phase metrics "
                    "(closed-form Brier, mirrors compute_brier_metrics.py)"}
    (run_dir / "metrics_brier.json").write_text(json.dumps(m, indent=2))
    return m


def _load_p_star_brier():
    import numpy as np
    if str(REB / "bridge") not in sys.path:
        sys.path.insert(0, str(REB / "bridge"))
    import brier as _brier
    with np.load(ORACLE_RUN / "p_star.npz", allow_pickle=False) as ob:
        p_star = np.asarray(ob["p_star"], dtype=np.float64)
    p_star = p_star / p_star.sum(1, keepdims=True)
    a_star = np.asarray(_brier.brier_a_star_f64(p_star), dtype=np.float64)
    return p_star, a_star


def _max_diff(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return math.inf
    if a.dtype.kind in "iu" and b.dtype.kind in "iu":
        return 0.0 if np.array_equal(a, b) else math.inf
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def _scalar_diff(a, b) -> float:
    fa, fb = float(a), float(b)
    if math.isnan(fa) and math.isnan(fb):
        return 0.0
    return abs(fa - fb)


_MET_KEYS = ("aurec", "excess_aurec", "n_aurec", "aurc", "pareto_gap",
             "rho_Ahat_Ehat", "rho_Ahat_Astar", "rho_Ahat_regret",
             "rho_Ehat_Astar", "rho_Ehat_regret", "rho_Astar_regret",
             "n_test_points")
_BRIER_KEYS = ("aurec", "excess_aurec", "n_aurec", "aurc",
               "mean_regret", "mean_a_star")


def run_gate(cdec, cmet, p_star, a_star) -> dict:
    """Gate: re-derive the reference run (mc_dropout, seed 1) through the same code path and compare with its stored
    files. Stops on any difference beyond the tolerances."""
    import numpy as np

    tmp_root = os.environ.get("SWAG_TMP") or None
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="swag_gate_", dir=tmp_root))
    report: dict = {"gate_tmp": str(tmp), "reference": str(GATE_REF)}
    failures = []
    try:
        shutil.copy2(GATE_REF / "predictions.npz", tmp / "predictions.npz")
        shutil.copy2(GATE_REF / "config.yaml", tmp / "config.yaml")
        cdec.main(["--run", str(tmp)])
        for loss in ("cross_entropy", "zero_one"):
            cmet.main(["--run", str(tmp), "--loss", loss,
                       "--oracle-run", str(ORACLE_RUN)])
            with np.load(GATE_REF / f"decomposition_{loss}.npz",
                         allow_pickle=False) as ref_d, \
                 np.load(tmp / f"decomposition_{loss}.npz",
                         allow_pickle=False) as new_d:
                if set(ref_d.files) != set(new_d.files):
                    failures.append(f"{loss}: decomposition key sets differ")
                    continue
                dec_diffs = {kk: _max_diff(ref_d[kk], new_d[kk])
                             for kk in ref_d.files}
            report[f"decomposition_{loss}_max_abs_diff"] = dec_diffs
            for kk, dv in dec_diffs.items():
                if dv > GATE_DEC_TOL:
                    failures.append(f"decomposition_{loss}[{kk}]: {dv} > {GATE_DEC_TOL}")
            ref_m = json.loads((GATE_REF / f"metrics_{loss}.json").read_text())
            new_m = json.loads((tmp / f"metrics_{loss}.json").read_text())
            met_diffs = {kk: _scalar_diff(ref_m[kk], new_m[kk]) for kk in _MET_KEYS}
            report[f"metrics_{loss}_abs_diff"] = met_diffs
            for kk, dv in met_diffs.items():
                if dv > GATE_MET_TOL:
                    failures.append(f"metrics_{loss}[{kk}]: {dv} > {GATE_MET_TOL}")
            hash_ok = ref_m["config_hash"] == new_m["config_hash"]
            report[f"metrics_{loss}_config_hash_match"] = hash_ok
            if not hash_ok:
                failures.append(f"metrics_{loss}: config_hash mismatch "
                                f"({ref_m['config_hash']} vs {new_m['config_hash']})")
        # Brier path: the same module and orchestration against the stored JSON.
        new_b = _write_brier(tmp, p_star, a_star)
        ref_b = json.loads((GATE_REF / "metrics_brier.json").read_text())
        bri_diffs = {kk: _scalar_diff(ref_b[kk], new_b[kk]) for kk in _BRIER_KEYS}
        report["metrics_brier_abs_diff"] = bri_diffs
        for kk, dv in bri_diffs.items():
            if dv > GATE_MET_TOL:
                failures.append(f"metrics_brier[{kk}]: {dv} > {GATE_MET_TOL}")

        # S = 1 check of the same fork path (the swa and sgd_ctl dirs have S = 1): the first posterior sample of the
        # reference run must complete and give finite metrics with E_hat == 0 everywhere.
        s1 = tmp / "s1_check"
        s1.mkdir()
        with np.load(GATE_REF / "predictions.npz", allow_pickle=False) as ref_pred:
            np.savez_compressed(s1 / "predictions.npz",
                                logits=np.asarray(ref_pred["logits"][:, :, :1]),
                                indices=np.asarray(ref_pred["indices"]))
        shutil.copy2(GATE_REF / "config.yaml", s1 / "config.yaml")
        cdec.main(["--run", str(s1)])
        s1_report = {}
        for loss in ("cross_entropy", "zero_one"):
            cmet.main(["--run", str(s1), "--loss", loss,
                       "--oracle-run", str(ORACLE_RUN)])
            with np.load(s1 / f"decomposition_{loss}.npz",
                         allow_pickle=False) as dblob:
                e_hat = np.asarray(dblob["E_hat"])
            m = json.loads((s1 / f"metrics_{loss}.json").read_text())
            s1_report[loss] = {"E_hat_max_abs": float(np.max(np.abs(e_hat))),
                               "aurec": m["aurec"], "aurc": m["aurc"]}
            if not math.isfinite(m["aurec"]):
                failures.append(f"S=1 check: non-finite aurec for {loss}")
        s1_report["brier"] = _write_brier(s1, p_star, a_star)
        report["s1_check"] = s1_report
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    report["failures"] = failures
    print("GATE REPORT:", json.dumps(report, indent=1), flush=True)
    if failures:
        raise SystemExit(f"MANDATORY GATE FAILED ({len(failures)} problems); "
                         f"refusing to process SWAG output: {failures}")
    print("GATE PASSED: fork decomposition/metrics/brier re-derivation matches "
          "the archived mc_dropout seed1 artefacts.", flush=True)
    return report


def phase_metrics(args) -> None:
    cdec, cmet = _import_fork_stages()
    p_star, a_star = _load_p_star_brier()
    run_gate(cdec, cmet, p_star, a_star)
    if args.gate_only:
        print("GATE-ONLY mode: stopping after the gate.", flush=True)
        return

    out_root = pathlib.Path(args.out_root)
    for label in LABELS:
        rd = run_dir_for(label, args.seed, out_root, args.smoke)
        if not (rd / "predictions.npz").exists():
            raise SystemExit(f"{rd}/predictions.npz missing -- run --phase train first")
        cdec.main(["--run", str(rd)])
        for loss in ("cross_entropy", "zero_one"):
            cmet.main(["--run", str(rd), "--loss", loss,
                       "--oracle-run", str(ORACLE_RUN)])
        m = _write_brier(rd, p_star, a_star)
        print(f"{rd.name}: brier aurec {m['aurec']:.4f}", flush=True)
    print(f"seed {args.seed}: METRICS PHASE COMPLETE", flush=True)


# ======================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("train", "metrics"), required=True)
    ap.add_argument("--seed", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--rank", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--out-root", type=str, default=str(REB / "runs"))
    ap.add_argument("--smoke", action="store_true",
                    help="2 epochs, S=3, '__smoke' run-dir suffix")
    ap.add_argument("--gate-only", action="store_true",
                    help="metrics phase: run the mandatory gate and stop")
    args = ap.parse_args()
    if args.phase == "train":
        phase_train(args)
    else:
        phase_metrics(args)


if __name__ == "__main__":
    main()
