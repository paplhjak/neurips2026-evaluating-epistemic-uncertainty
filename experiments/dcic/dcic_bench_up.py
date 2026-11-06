"""DCIC runs on upstream probly (github.com/pwhofman/probly at 9b35ae48); used for SWAG.

A port of dcic_bench.py to upstream probly. Every benchmark name that dcic_bench.py and dcic_soft_labels.py use
exists unchanged at 9b35ae48, so this module imports both and reuses their data, fold rotation, recipe, training,
prediction and soft-label code in the upstream environment. New are the run naming, the output root, the provenance
fields of meta.json and the label swag:

  <native>    the nine benchmark-native methods of dcic_bench.py in their upstream form (MFVI with the KL
              correction of upstream #524)
  swag        upstream probly.method.swag (max_rank 20, scale 0.5): base = the DCIC recipe of the
              native methods (tv_resnet18 ImageNet init + fresh head, AdamW 3e-4 wd 1e-4, batch 32,
              cosine 100 epochs, early stop 20 on the 10% val split, AMP, grad clip 1.0, best val
              loss), then --swag-epochs of SGD at the constant --swag-lr (momentum 0.9, wd 1e-4,
              batch 32, fp32, the training augmentation), one collect_swag per epoch end; prediction
              with --swag-samples posterior draws, each with BatchNorm re-estimated on the augmented
              training rows (torch.optim.swa_utils.update_bn), as for CIFAR-10 (cifar10h/swag_controlled.py).
              The learning rate and the collection window are chosen on validation data by dcic_swag_select.py
              (lr 1e-2, all 40 epochs).

--train-labels majority trains on one label per image, soft on the annotator distribution. Run directories:
$EUEVAL_WORKDIR/runs_dcic_up/20261020_up_<label>_<hard|soft>_<ds>_seed<s>/ with the files of dcic_bench.py
(predictions.npz, config.yaml, meta.json, views.json; model.pt for native labels). The SWAG statistics (about 1 GB
per run) go to $EUEVAL_SCRATCH/dcic_up_swag/<run>/swag.pt. Stage 2 (dcic_bench_up.sbatch) runs the decomposition and
metrics of the epistemic-eval fork as for every other DCIC run.

Upstream environment only:
    PYTHONPATH=$EUEVAL_PROBLY_UPSTREAM/src \
      $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python dcic_bench_up.py --label swag \
      --dataset pig --seed 1 --train-labels soft --swag-lr 1e-2 --swag-collect-from 1
"""

from __future__ import annotations
import paths as eueval_paths  # working directory and probly checkouts from EUEVAL_* variables (common/paths.py)

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from omegaconf import OmegaConf

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import dcic_bench as DB  # noqa: E402  (imports al_bench and the benchmark modules of the active env)
from dcic_bench import DEVICE, al_bench, bench_builders, bench_tf, bench_train, bench_utils, dseed  # noqa: E402

import probly  # noqa: E402
from probly.method.swag import collect_swag, swag  # noqa: E402
from probly.representer import representer  # noqa: E402

PROBLY_COMMIT = "9b35ae48"
PROBLY_REPO = "github.com/pwhofman/probly"
REB = DB.REB
DATE = "20261020"
OUT_ROOT = REB / "runs_dcic_up"
SWAG_STORE = pathlib.Path(f"{eueval_paths.SCRATCH}/dcic_up_swag")
NATIVE = tuple(al_bench.METHODS)
LABELS = (*NATIVE, "swag")
KIND = {"majority": "hard", "soft": "soft"}

# SWAG trains a plain classifier with the recipe of the native methods: an in-process METHODS entry
# lets dcic_bench.make_cfg take the CIFAR pool's base config (al_bench.py itself is not modified).
al_bench.METHODS.setdefault("swag", ("base", "logits_nks", {}, "swag"))


def run_name(label: str, key: str, seed: int, train_labels: str) -> str:
    return f"{DATE}_up_{label}_{KIND[train_labels]}_{key}_seed{seed}"


def assert_upstream() -> None:
    src = pathlib.Path(probly.__file__).resolve()
    if "probly_9b35ae48" not in str(src):
        raise SystemExit(f"probly imported from {src}, not the upstream clone vendor/probly_9b35ae48")


# --------------------------------------------------------------------------
# SWAG
# --------------------------------------------------------------------------
def fit_swag(key: str, seed: int, epochs: int, workers: int, smoke: bool, train_labels: str, swag_lr: float,
             swag_epochs: int, collect_from: int = 1):
    """Base classifier with the native recipe, then constant-lr SGD with one collect_swag per epoch."""
    soft = train_labels == "soft"
    fold, train_idx, test_idx = DB.fold_split(key, seed)
    train_rows, val_rows = DB.train_val_split(train_idx, seed)
    if smoke:
        train_rows, val_rows = train_rows[:256], val_rows[:64]
    K = DB._parse_annotations(key)[3]
    DB.patch_benchmark(key, K)
    cfg = DB.make_cfg("swag", key, seed, epochs, workers, train_labels=train_labels)
    if soft:
        import dcic_soft_labels  # noqa: PLC0415
        dcic_soft_labels.install(bench_train, bench_tf, bench_builders, class_counts=None)  # _accuracy for val
    train_loader = DB.make_loader(key, train_rows, train=True, batch_size=32, workers=workers,
                                  seed=dseed("dcic-bench-shuffle", key, seed, "swag"), soft_targets=soft)
    val_loader = DB.make_loader(key, val_rows, train=False, batch_size=64, workers=workers, soft_targets=soft)
    bench_utils.set_seed(dseed("dcic-bench-fit", "swag", key, seed, "swag"))
    base = DB._get_base_model("tv_resnet18", K).to(DEVICE)
    run = DB.wandb.init(mode="disabled", project="dcic_bench_up")
    t0 = time.time()
    bench_train._training_loop(base, train_loader, val_loader, cfg, DEVICE, run,
                               bench_train._build_train_kwargs(cfg),
                               train_fn=DB.train_epoch_cross_entropy, val_fn=DB.validate_cross_entropy)
    run.finish()
    t_base = time.time() - t0
    hard_test = DB._parse_annotations(key)[1][test_idx].argmax(1)

    p_test = DB._parse_annotations(key)[1][test_idx]

    @torch.no_grad()
    def test_eval(m) -> dict:
        """Accuracy, NLL of the majority label and cross-entropy to p* of one network on the test fold."""
        m.eval()
        logp = np.concatenate([F.log_softmax(m(x.to(DEVICE, non_blocking=True)).float(), dim=1).cpu().numpy()
                               for x, _ in DB.make_loader(key, test_idx, train=False, batch_size=128, workers=workers)])
        return {"acc": float((logp.argmax(1) == hard_test).mean()),
                "nll": float(-logp[np.arange(len(hard_test)), hard_test].mean()),
                "ce_pstar": float(-(p_test * logp).sum(1).mean())}

    def test_acc(m) -> float:
        return test_eval(m)["acc"]

    base_eval = test_eval(base)
    base_acc = base_eval["acc"]
    print(f"    [swag {key} s{seed} {KIND[train_labels]}] base test {base_eval} ({t_base:.0f}s)", flush=True)

    sw = swag(base, max_rank=20, scale=0.5).to(DEVICE)  # deep copy of the trained base
    opt = torch.optim.SGD(sw.model.parameters(), lr=swag_lr, momentum=0.9, weight_decay=1e-4)
    swag_loader = DB.make_loader(key, train_rows, train=True, batch_size=32, workers=workers,
                                 seed=dseed("dcic-up-swag-shuffle", key, seed), soft_targets=soft)
    n_epochs = 2 if smoke else swag_epochs
    losses = []
    for epoch in range(n_epochs):
        sw.model.train()
        total, nb = 0.0, 0
        for x, y in swag_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            loss = F.cross_entropy(sw.model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        if not np.isfinite(total):
            raise RuntimeError(f"SWAG phase diverged at epoch {epoch + 1} with lr {swag_lr}")
        if epoch + 1 >= (1 if smoke else collect_from):
            collect_swag(sw)
        losses.append(total / max(nb, 1))
        print(f"    [swag {key} s{seed} {KIND[train_labels]}] epoch {epoch + 1}/{n_epochs} lr {swag_lr} "
              f"loss {losses[-1]:.4f} collected {int(sw.num_collected)}", flush=True)
    sgd_eval = test_eval(sw.model)  # last SGD iterate, BatchNorm as trained
    final_sgd_acc = sgd_eval["acc"]
    print(f"    [swag {key} s{seed} {KIND[train_labels]}] final SGD iterate test {sgd_eval}", flush=True)
    # SWA (the posterior mean) with BatchNorm re-estimated; norms and cosines of the deviation matrix go to meta.json
    sw.load_mean_parameters()
    torch.optim.swa_utils.update_bn(DB.make_loader(key, train_rows, train=True, batch_size=64, workers=workers,
                                                   seed=dseed("dcic-up-swag-bn", key, seed, "swa"), soft_targets=soft),
                                    sw.model, device=DEVICE)
    swa_eval = test_eval(sw.model)
    print(f"    [swag {key} s{seed} {KIND[train_labels]}] SWA test {swa_eval}", flush=True)
    n_col, R = int(sw.num_collected), sw.deviations.shape[0]
    order = list(range(n_col)) if n_col <= R else [(n_col + i) % R for i in range(R)]  # chronological rows
    dev = sw.deviations[order].double()
    norms = dev.norm(dim=1)
    unit = dev / norms.clamp_min(1e-30)[:, None]
    cos = (unit @ unit.T).cpu().numpy()
    k = len(order)
    drift = {"dev_norm_chrono": [float(v) for v in norms.cpu()],
             "dev_cos_mean_offdiag": float((cos.sum() - np.trace(cos)) / max(k * (k - 1), 1)),
             "dev_cos_consecutive_mean": float(np.mean([cos[i, i + 1] for i in range(k - 1)])) if k > 1 else None,
             "dev_cos_first_last": float(cos[0, -1]) if k > 1 else None,
             "sigma_diag_mean": float((sw.sq_mean - sw.mean.square()).clamp_min(0).sqrt().mean())}
    print(f"    [swag {key} s{seed} {KIND[train_labels]}] deviations: norms first/last {drift['dev_norm_chrono'][0]:.3f}/"
          f"{drift['dev_norm_chrono'][-1]:.3f}, mean pairwise cos {drift['dev_cos_mean_offdiag']:.3f}, "
          f"consecutive cos {drift['dev_cos_consecutive_mean']}", flush=True)
    info = {"n_train": int(len(train_rows)), "n_val": int(len(val_rows)), "K": K, "test_fold": fold,
            "n_test": int(len(test_idx)), "train_wall_s": time.time() - t0, "base_wall_s": t_base,
            "base_test_accuracy": base_acc, "final_sgd_test_accuracy": final_sgd_acc,
            "base_test": base_eval, "final_sgd_test": sgd_eval, "swa_test": swa_eval, "swag_collect_from": collect_from,
            **drift,
            "swag_lr": swag_lr, "swag_epochs": n_epochs, "swag_epoch_loss": losses, "swag_max_rank": 20,
            "swag_scale": 0.5, "swag_collected": int(sw.num_collected),
            "train_labels": KIND[train_labels]}
    return sw, base, cfg, train_rows, test_idx, info


@torch.no_grad()
def swag_predict(sw, key: str, train_rows, folds: dict, K: int, seed: int, n_samples: int, workers: int,
                 soft: bool) -> dict:
    """{fold name: (n, K, S) log-probabilities}; every draw gets BatchNorm re-estimated on the training rows."""
    # Draw every posterior sample first, each with its own BatchNorm statistics (kept on the GPU, ~45 MB per
    # draw), then pass every fold once and evaluate all draws per batch with torch.func.functional_call.
    states = []
    for s in range(n_samples):
        torch.manual_seed(dseed("dcic-up-swag-sample", key, seed, s))
        sw.sample_parameters()
        bn_loader = DB.make_loader(key, train_rows, train=True, batch_size=64, workers=workers,
                                   seed=dseed("dcic-up-swag-bn", key, seed, s), soft_targets=soft)
        torch.optim.swa_utils.update_bn(bn_loader, sw.model, device=DEVICE)
        states.append({k: v.detach().clone() for k, v in sw.model.state_dict().items()})
    sw.model.eval()
    out = {}
    for name, (ds, idx) in folds.items():
        chunks = []
        for x, _ in DB.make_loader(ds, idx, train=False, batch_size=128, workers=workers):
            x = x.to(DEVICE, non_blocking=True)
            chunks.append(np.stack([F.log_softmax(torch.func.functional_call(sw.model, st, (x,)).float(), dim=1)
                                    .cpu().numpy() for st in states], axis=2))
        out[name] = np.concatenate(chunks, axis=0).astype(np.float32)
    hard = DB._parse_annotations(key)[1][folds["test"][1]].argmax(1)
    accs = [(out["test"][:, :, s].argmax(1) == hard).mean() for s in range(n_samples)]
    print(f"    [swag {key} s{seed}] {n_samples} draws, test accuracy per draw {np.min(accs):.4f}-{np.max(accs):.4f}",
          flush=True)
    return out


def fork_method_cfg(label: str, payload: dict) -> dict:
    if label in NATIVE:
        cfg = al_bench.method_cfg_for_fork(label, payload)
    else:
        cfg = {"name": label, "output_schema": "logits_nks", "n_samples": int(payload["logits"].shape[2]),
               "method_module": "experiments.epistemic_eval.methods.mc_dropout", "al_bench_native": True}
    cfg["probly_commit"] = PROBLY_COMMIT
    return cfg


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True, choices=LABELS)
    ap.add_argument("--dataset", required=True, choices=DB.DATASETS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-root", type=pathlib.Path, default=OUT_ROOT)
    ap.add_argument("--train-labels", choices=DB.TRAIN_LABELS, default="majority")
    ap.add_argument("--swag-lr", type=float, default=1e-2,
                    help="chosen on validation log-loss (bridge/dcic_swag_select.py; Benthic and Pig, seed 1, one label per image)")
    ap.add_argument("--swag-epochs", type=int, default=40)
    ap.add_argument("--swag-samples", type=int, default=30)
    ap.add_argument("--swag-collect-from", type=int, default=1,
                    help="first SGD epoch (1-based) whose end-of-epoch weights are collected")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-ood", action="store_true")
    args = ap.parse_args()
    assert_upstream()
    label, key, seed, W, tl = args.label, args.dataset, args.seed, args.num_workers, args.train_labels
    epochs = 2 if args.smoke else args.epochs
    if args.smoke and args.out_root.resolve() == OUT_ROOT.resolve():
        raise SystemExit("--smoke needs a scratch --out-root")
    run_dir = args.out_root / run_name(label, key, seed, tl)
    if (run_dir / "views.json").exists() and not args.smoke:
        print(f"exists, skip: {run_dir}")
        return 0
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    K = DB._parse_annotations(key)[3]
    others = [] if args.no_ood else [o for o in DB.DATASETS if o != key]
    ood_idx = {}
    for o in others:
        o_idx = DB.fold_split(o, seed)[2]
        ood_idx[o] = o_idx[:64] if args.smoke else o_idx
    extra_meta: dict = {}

    if label in NATIVE:
        model, cfg, test_idx, info = DB.fit(label, key, seed, epochs, W, args.smoke, train_labels=tl)
        payload = DB.predict_rows(label, model, key, test_idx, K, seed, "test", W)
        ood_payloads = {o: DB.predict_rows(label, model, o, ood_idx[o], K, seed, f"ood-{o}", W) for o in others}
        torch.save({"model_state_dict": bench_train._get_state_dict(model),
                    "config": OmegaConf.to_container(cfg, resolve=True)}, run_dir / "model.pt")
        recipe = DB_RECIPE[tl]
    elif label == "swag":
        sw, _base, cfg, train_rows, test_idx, info = fit_swag(key, seed, epochs, W, args.smoke, tl, args.swag_lr,
                                                              args.swag_epochs, args.swag_collect_from)
        folds = {"test": (key, test_idx), **{f"ood-{o}": (o, ood_idx[o]) for o in others}}
        n_s = 3 if args.smoke else args.swag_samples
        preds = swag_predict(sw, key, train_rows, folds, K, seed, n_s, W, soft=tl == "soft")
        payload = {"logits": preds["test"]}
        ood_payloads = {o: {"logits": preds[f"ood-{o}"]} for o in others}
        hard_test = DB._parse_annotations(key)[1][test_idx].argmax(1)
        info["swag_draw_test_accuracy"] = [float((preds["test"][:, :, s].argmax(1) == hard_test).mean())
                                           for s in range(preds["test"].shape[2])]
        eu_t, _tu_t, mean_t = al_bench.scores_from_payload(payload)
        logm = np.log(np.clip(mean_t, 1e-12, None))
        p_t = DB._parse_annotations(key)[1][test_idx]
        info["swag_test"] = {"acc": float((mean_t.argmax(1) == hard_test).mean()),
                             "nll": float(-logm[np.arange(len(hard_test)), hard_test].mean()),
                             "ce_pstar": float(-(p_t * logm).sum(1).mean()), "mi_mean": float(eu_t.mean()),
                             "mi_median": float(np.median(eu_t))}
        print(f"    [swag {key} s{seed}] SWAG predictive test {info['swag_test']}", flush=True)
        store = SWAG_STORE / run_dir.name
        store.mkdir(parents=True, exist_ok=True)
        torch.save({"swag_state_dict": sw.state_dict(), "config": OmegaConf.to_container(cfg, resolve=True),
                    "info": info}, store / "swag.pt")
        extra_meta["swag_state"] = str(store / "swag.pt")
        info["swag_samples"] = n_s
        recipe = (DB_RECIPE[tl].replace("(BE 8 x 10 members)", "").replace("(BE 32//10)", "")
                  + f"; then SWAG (upstream probly.method.swag, max_rank 20, scale 0.5): {info['swag_epochs']} epochs "
                  f"SGD constant lr {args.swag_lr} momentum 0.9 wd 1e-4 batch 32 fp32, one collect per epoch, "
                  f"{n_s} draws with BatchNorm re-estimated on the augmented training rows")

    eu, tu, mean = al_bench.scores_from_payload(payload)
    p_star = DB._parse_annotations(key)[1][test_idx]
    correct = mean.argmax(axis=1) == p_star.argmax(axis=1)
    acc, n = float(correct.mean()), len(test_idx)
    np.savez_compressed(run_dir / "predictions.npz", **payload, indices=np.arange(n, dtype=np.int64))
    fork_cfg = {"dataset": DB.dataset_cfg(key), "method": fork_method_cfg(label, payload), "seed": int(seed),
                "train_labels": KIND[tl]}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(fork_cfg, sort_keys=True))
    views = {"label": label, "dataset": key, "seed": seed, "n_test": int(n), "accuracy": acc,
             "train_labels": KIND[tl], "probly_commit": PROBLY_COMMIT,
             "sp_auroc_eu": DB.auroc(eu[correct], eu[~correct]) if 0 < correct.sum() < n else None,
             "sp_auroc_tu": DB.auroc(tu[correct], tu[~correct]) if 0 < correct.sum() < n else None,
             "eu_mean": float(eu.mean()), "tu_mean": float(tu.mean()), "ood": {}}
    for o, po in ood_payloads.items():
        eu_o, tu_o, _ = al_bench.scores_from_payload(po)
        views["ood"][o] = {"n_ood": int(len(ood_idx[o])), "auroc_eu": DB.auroc(eu, eu_o),
                           "auroc_tu": DB.auroc(tu, tu_o), "eu_ood_mean": float(eu_o.mean())}
    if views["ood"]:
        views["ood_auroc_eu_mean"] = float(np.mean([v["auroc_eu"] for v in views["ood"].values()]))
        views["ood_auroc_tu_mean"] = float(np.mean([v["auroc_tu"] for v in views["ood"].values()]))
    (run_dir / "views.json").write_text(json.dumps(views, indent=1))
    (run_dir / "meta.json").write_text(json.dumps({
        "built_by": "bridge/dcic_bench_up.py (DCIC panel on upstream probly)", "label": label, "dataset": key,
        "seed": seed, "smoke": bool(args.smoke), "epochs": epochs, "test_accuracy": acc, **info, **extra_meta,
        "probly_repo": PROBLY_REPO, "probly_commit": PROBLY_COMMIT, "probly_src": str(pathlib.Path(probly.__file__).parent),
        "recipe": recipe, "total_wall_s": time.time() - t0}, indent=1, default=str))
    print(f"DONE {run_dir.name}: acc {acc:.4f} sp_eu {views['sp_auroc_eu']} "
          f"ood_eu {views.get('ood_auroc_eu_mean')} ({time.time() - t0:.0f}s)", flush=True)
    return 0


DB_RECIPE = {
    "majority": ("torchvision resnet18 ImageNet init, AdamW 3e-4 wd 1e-4 (bayesian wd 0), batch 32 "
                 "(BE 8 x 10 members), cosine, 100 epochs, early stop patience 20 on 10% val of non-test folds, "
                 "hard argmax labels, AMP, grad clip 1.0, hflip, 224px; upstream probly 9b35ae48"),
    "soft": ("torchvision resnet18 ImageNet init, AdamW 3e-4 wd 1e-4 (bayesian wd 0), batch 32 "
             "(BE 8 x 10 members), cosine, 100 epochs, early stop patience 20 on 10% val of non-test "
             "folds, SOFT labels (normalised vote histograms) for train and val (soft val loss for "
             "early stopping), PostNet soft class counts, AMP, grad clip 1.0, hflip, 224px; upstream probly 9b35ae48"),
}


if __name__ == "__main__":
    raise SystemExit(main())
