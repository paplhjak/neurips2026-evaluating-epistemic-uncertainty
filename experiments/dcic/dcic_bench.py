"""Train one benchmark-native method on one DCIC dataset and seed; export its predictions and views.

The method (one of the nine of al_bench.METHODS) is trained with the training loop of the probly benchmark on the
seed's non-test folds and evaluated on its test fold. The run directory receives:

  * ``predictions.npz`` in the schema of the epistemic-eval fork (logits (N, K, S) or Dirichlet ``alpha``), evaluated
    in the job's second stage by the fork's compute_decomposition.py and compute_metrics.py against the per-seed
    oracle run (dcic_bench.sbatch);
  * ``views.json``: test accuracy against the argmax of the annotator distribution, the selective-prediction AUROC of
    the epistemic (EU) and total (TU) score for misclassification, and the far-OOD AUROC against the seed-matched
    test fold of every other DCIC dataset (the protocol of dcic_ood.py, computed here because these methods score
    through the representer API of the benchmark);
  * ``model.pt`` (benchmark checkpoint format), ``config.yaml`` (fork schema) and ``meta.json``.

Recipe (the training block of the fork's dataset configs): torchvision ResNet-18 with ImageNet weights and a fresh
K-class head, AdamW lr 3e-4, weight decay 1e-4, batch 32, cosine schedule over 100 epochs, early stopping with
patience 20 on a 10% validation split of the non-test folds, horizontal flips, 224 px, ImageNet normalization. The
test fold of seed s is sorted(folds)[s % 5]. Settings that differ from the fork's own DCIC methods: the benchmark's
AMP and gradient clipping at 1.0; BatchEnsemble with batch 8, each image tiled over the 10 members; SubEnsemble heads
trained on cached, non-augmented backbone features after the end-to-end warm-up; MFVI with weight decay 0 and the
posterior mean initialized from the pretrained weights.

Training labels (--train-labels): ``majority`` trains and validates on one label per image (the argmax of the
votes; the benchmark's per-method losses take integer targets); ``soft`` uses the annotator distribution
(normalized vote histograms, float32 (B, K)) for training and validation, with the losses generalized in
dcic_soft_labels.py and PostNet's class counts replaced by soft counts. All seeds (initialization, batch order,
flips) are the same under both, so the two runs of a cell are paired. Run directories under $EUEVAL_WORKDIR:
runs_dcic/20260906_bench_<label>_<ds>_seed<s> (one label) and runs_dcic_labels/20261001_lbl_<label>_soft_<ds>_seed<s>
(annotator distribution; config.yaml and views.json carry train_labels: soft).

Runs in the probly benchmark environment:
    PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python dcic_bench.py --label sngp --dataset pig --seed 1
"""

from __future__ import annotations
import paths as eueval_paths  # working directory and probly checkouts from EUEVAL_* variables (common/paths.py)

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torchvision.models as tm
import yaml
from omegaconf import OmegaConf
from PIL import Image
from torch import nn
from torchvision import transforms as T1
from torchvision.models import ResNet18_Weights

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")
_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import wandb  # noqa: E402

import al_bench  # noqa: E402  (METHODS table, config loader, score helpers)
from probly.representer import representer  # noqa: E402
from probly_benchmark import builders as bench_builders  # noqa: E402
from probly_benchmark import metadata as bench_meta  # noqa: E402
from probly_benchmark import models as bench_models  # noqa: E402
from probly_benchmark import train as bench_train  # noqa: E402
from probly_benchmark import train_funcs as bench_tf  # noqa: E402
from probly_benchmark import utils as bench_utils  # noqa: E402
from probly_benchmark.builders import BuildContext, build_model  # noqa: E402
from probly_benchmark.train_funcs import train_epoch_cross_entropy, validate_cross_entropy  # noqa: E402

HOME = pathlib.Path.home()
ARCHIVE = eueval_paths.PROBLY_RECORD
REB = eueval_paths.WORKDIR
DATA_ROOT = ARCHIVE / "data"
DATE = "20260906"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASETS = ("benthic", "dcic_synthetic", "mice_bone", "pig", "plankton", "quality_mri",
            "treeversity_1", "treeversity_6", "turkey")
LABELS = tuple(al_bench.METHODS)  # sngp batchensemble het_net bayesian subensemble postnet natpn mc_dropout_p05 dropconnect_p05
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
TRAIN_TF = T1.Compose([T1.RandomHorizontalFlip(), T1.Resize((224, 224)), T1.ToTensor(), T1.Normalize(*IMAGENET)])
EVAL_TF = T1.Compose([T1.Resize((224, 224)), T1.ToTensor(), T1.Normalize(*IMAGENET)])
LOG_EPS = float(np.finfo(np.float32).tiny)
dseed = al_bench.dseed
TRAIN_LABELS = ("majority", "soft")
#: default output root per --train-labels; annotator-distribution runs are kept out of runs_dcic/, which holds the
#: one-label runs collected by common/local/finalize_dcic.sh
OUT_ROOT = {"majority": REB / "runs_dcic", "soft": REB / "runs_dcic_labels"}
SOFT_DATE = "20261001"


def run_name(label: str, key: str, seed: int, train_labels: str = "majority") -> str:
    """Run-directory name; soft runs follow the naming of the label-protocol runs, <date>_lbl_<method>_<soft|hard>_<ds>_seed<s>."""
    if train_labels == "majority":
        return f"{DATE}_bench_{label}_{key}_seed{seed}"
    return f"{SOFT_DATE}_lbl_{label}_{train_labels}_{key}_seed{seed}"


# --------------------------------------------------------------------------
# DCIC data (copied from the epistemic-eval fork: probly.datasets.torch.DCICDataset and
# experiments/epistemic_eval/datasets/dcic.py; lazy image loading,
# deterministic str-sorted class columns, fold rotation)
# --------------------------------------------------------------------------
_cfg_cache: dict[str, dict] = {}
_ann_cache: dict[str, tuple] = {}


def dataset_cfg(key: str) -> dict:
    if key not in _cfg_cache:
        _cfg_cache[key] = yaml.safe_load(
            (ARCHIVE / f"experiments/epistemic_eval/configs/datasets/{key}.yaml").read_text())
    return json.loads(json.dumps(_cfg_cache[key]))


def _parse_annotations(key: str):
    """(image_paths, targets (n,K) float64, hard (n,) int64, K) in first-appearance order."""
    if key in _ann_cache:
        return _ann_cache[key]
    folder = DATA_ROOT / str(dataset_cfg(key)["loader"]["dcic_name"])
    with (folder / "annotations.json").open() as f:
        annotations = json.load(f)
    image_labels: dict[str, list] = {}
    for entry in annotations:
        for a in entry["annotations"]:
            image_labels.setdefault(a["image_path"], []).append(a["class_label"])
    paths = list(image_labels)
    uniq = sorted({lab for labs in image_labels.values() for lab in labs}, key=str)
    mapping = {lab: i for i, lab in enumerate(uniq)}
    K = len(uniq)
    targets = np.zeros((len(paths), K), dtype=np.float64)
    for i, p in enumerate(paths):
        for lab in image_labels[p]:
            targets[i, mapping[lab]] += 1
    targets /= targets.sum(axis=1, keepdims=True)
    declared = int(dataset_cfg(key)["classifier"]["num_classes"])
    if K != declared:
        raise ValueError(f"{key}: {K} classes on disk vs {declared} declared")
    _ann_cache[key] = (paths, targets, targets.argmax(axis=1).astype(np.int64), K)
    return _ann_cache[key]


class DCIC(torch.utils.data.Dataset):
    """Lazy DCIC image dataset; yields (image, int argmax label), or (image, float32 (K,) vote
    distribution) with soft_targets=True."""

    def __init__(self, key: str, transform, soft_targets: bool = False) -> None:
        self.paths, self.soft, self.hard, self.num_classes = _parse_annotations(key)
        self.root = DATA_ROOT  # image paths are '<DCICName>/<fold>/<file>'
        self.transform = transform
        self.targets = self.hard.tolist()  # builders._class_counts fast path
        self.soft_targets = bool(soft_targets)
        self.soft32 = self.soft.astype(np.float32) if self.soft_targets else None  # float64 would not
        # match the fp32 logits the losses see under AMP

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.root / self.paths[i]) as f:
            img = f.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.soft_targets:
            return img, torch.from_numpy(self.soft32[i])
        return img, int(self.hard[i])


def fold_split(key: str, seed: int) -> tuple[str, np.ndarray, np.ndarray]:
    """(test_fold, train_idx, test_idx): test fold = sorted folds[seed % n] (fork convention)."""
    paths = _parse_annotations(key)[0]
    by_fold: dict[str, list[int]] = {}
    for i, p in enumerate(paths):
        parts = pathlib.PurePosixPath(p).parts
        by_fold.setdefault(parts[1] if len(parts) > 1 else "unknown_fold", []).append(i)
    folds = sorted(by_fold)
    test_fold = folds[int(seed) % len(folds)]
    test_idx = np.asarray(by_fold[test_fold], dtype=np.int64)
    train_idx = np.asarray([i for f, ix in by_fold.items() if f != test_fold for i in ix], dtype=np.int64)
    return test_fold, train_idx, test_idx


def train_val_split(train_idx: np.ndarray, seed: int, frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    idx = list(train_idx)
    perm = np.random.default_rng(int(seed)).permutation(len(idx))
    split = int(len(idx) * (1 - frac))
    shuffled = [idx[p] for p in perm]
    return np.asarray(shuffled[:split], dtype=np.int64), np.asarray(shuffled[split:], dtype=np.int64)


def make_loader(key: str, idx: np.ndarray, *, train: bool, batch_size: int, workers: int,
                seed: int | None = None, soft_targets: bool = False):
    ds = DCIC(key, TRAIN_TF if train else EVAL_TF, soft_targets=soft_targets)
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    # drop_last on the training loader: a trailing batch of size 1 (e.g. Pig's 7297 train rows with
    # batch 32) breaks BatchNorm in train mode (PostNet/NatPN latent BN, ResNet BN).
    return torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, np.asarray(idx).tolist()), batch_size=batch_size, shuffle=train,
        num_workers=workers, pin_memory=True, drop_last=bool(train), generator=gen, persistent_workers=False)


# --------------------------------------------------------------------------
# benchmark patches: torchvision resnet18 base model, AdamW, dataset metadata
# --------------------------------------------------------------------------
_ORIG_GET_BASE = bench_models.get_base_model


def _get_base_model(name, num_classes, pretrained=False, in_features=None, **kw):  # noqa: ARG001
    if name in ("tv_resnet18", "tv_resnet18_encoder"):
        m = tm.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)  # DCIC recipe: always ImageNet init
        m.fc = nn.Identity() if name.endswith("_encoder") else nn.Linear(m.fc.in_features, num_classes)
        return m
    return _ORIG_GET_BASE(name, num_classes, pretrained, in_features, **kw)


def patch_benchmark(key: str, K: int) -> None:
    bench_models.get_base_model = _get_base_model
    bench_train.OPTIMIZERS["adamw"] = torch.optim.AdamW
    bench_meta.DATASETS[key] = bench_meta.DatasetMeta(num_classes=K, input_dim=(224, 224, 3),
                                                      base_model="tv_resnet18")
    bench_train._maybe_compile_forward = lambda _m, _d: None


def make_cfg(label: str, key: str, seed: int, epochs: int, workers: int, train_labels: str = "majority"):
    bench_name = al_bench.METHODS[label][0]
    cfg = al_bench.load_pool_config(bench_name)  # method params / train block of the CIFAR pool run
    cfg.update({
        "dataset": key, "base_model": "tv_resnet18", "model_type": "logit_classifier", "pretrained": False,
        "epochs": int(epochs), "batch_size": 32, "num_workers": int(workers), "pin_memory": True,
        "persistent_workers": False, "val_split": 0.1, "cal_split": 0.0, "seed": int(seed),
        "save_to_disk": False, "amp": True, "grad_clip_norm": 1.0,
        "optimizer": {"name": "adamw", "params": {"lr": 3e-4, "weight_decay": 1e-4}},
        "scheduler": {"name": "cosine"}, "early_stopping": {"patience": 20},
        "wandb": {"enabled": False, "entity": "probly", "project": "dcic_bench"},
        "dcic_recipe": "fork configs/datasets/<key>.yaml training block; hard labels; see dcic_bench.py",
    })
    if bench_name == "bayesian":
        cfg["optimizer"]["params"]["weight_decay"] = 0.0
        cfg["method"].setdefault("params", {})["use_base_weights"] = True
    if train_labels == "soft":  # only annotator-distribution configs carry train_labels
        cfg["train_labels"] = "soft"
        cfg["dcic_recipe"] = ("fork configs/datasets/<key>.yaml training block; soft labels (normalised vote "
                              "histograms) for train and val; see dcic_bench.py, dcic_soft_labels.py")
    return OmegaConf.create(cfg)


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def train_subensemble_cached(model, key, K, train_rows, val_rows, cfg, run, train_kwargs, workers, seed,
                             soft_targets: bool = False):
    """Benchmark SubEnsemble semantics, with heads trained on cached backbone features.

    soft_targets: warm-up and head targets are the (K,) vote distributions; the cached label tensors
    become (N, K) float32 and the CE train / val functions take them unchanged.
    """
    train_loader = make_loader(key, train_rows, train=True, batch_size=int(cfg.batch_size), workers=workers,
                               seed=dseed("dcic-bench-shuffle", key, seed, "warmup"), soft_targets=soft_targets)
    val_loader = make_loader(key, val_rows, train=False, batch_size=64, workers=workers, soft_targets=soft_targets)
    encoder = bench_models.get_base_model("tv_resnet18_encoder", K, pretrained=False).to(DEVICE)
    warm = nn.Sequential(encoder, nn.Linear(512, K).to(DEVICE))
    bench_train._training_loop(warm, train_loader, val_loader, cfg, DEVICE, run, train_kwargs,
                               train_fn=train_epoch_cross_entropy, val_fn=validate_cross_entropy,
                               log_prefix="phase1/")
    frozen = next(model[0].children())
    frozen.module.load_state_dict(encoder.state_dict())
    frozen.module.to(DEVICE).eval()

    @torch.no_grad()
    def feats(rows):
        xs, ys = [], []
        for x, y in make_loader(key, rows, train=False, batch_size=128, workers=workers, soft_targets=soft_targets):
            xs.append(frozen.module(x.to(DEVICE, non_blocking=True)).float().cpu())
            ys.append(y)
        return torch.cat(xs), torch.cat(ys)

    ftr, ytr = feats(train_rows)
    fva, yva = feats(val_rows)
    print(f"    [subensemble] cached features train {tuple(ftr.shape)} val {tuple(fva.shape)}", flush=True)
    for i, member in enumerate(model):
        head = member[1]
        gen = torch.Generator().manual_seed(dseed("dcic-bench-shuffle", key, seed, f"head{i}"))
        tl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(ftr, ytr), batch_size=int(cfg.batch_size),
                                         shuffle=True, generator=gen)
        vl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(fva, yva), batch_size=256)
        bench_train._training_loop(head, tl, vl, cfg, DEVICE, run, train_kwargs,
                                   train_fn=train_epoch_cross_entropy, val_fn=validate_cross_entropy,
                                   log_prefix=f"member_{i}/", param_groups=[{"params": list(head.parameters())}])


def fit(label: str, key: str, seed: int, epochs: int, workers: int, smoke: bool, train_labels: str = "majority"):
    """Static panel cell: train on the seed's non-test folds (10% val), return (model, cfg, test_idx, info)."""
    fold, train_idx, test_idx = fold_split(key, seed)
    train_rows, val_rows = train_val_split(train_idx, seed)
    if smoke:  # tiny train/val; the test fold stays complete (fork metrics need n == oracle rows)
        train_rows, val_rows = train_rows[:256], val_rows[:64]
    model, cfg, info = fit_rows(label, key, seed, train_rows, val_rows, epochs, workers, tag=label,
                                train_labels=train_labels)
    info.update({"test_fold": fold, "n_test": int(len(test_idx))})
    return model, cfg, test_idx, info


def fit_rows(label: str, key: str, seed: int, train_rows, val_rows, epochs: int, workers: int, tag: str,
             train_labels: str = "majority"):
    """Train the benchmark method on explicit train / val rows (shared by the static panel and AL arms).

    train_labels="soft": train and val targets are the vote distributions. Seeds deliberately do not
    depend on train_labels, so a soft run is paired with the majority run of the same cell.
    """
    if train_labels not in TRAIN_LABELS:
        raise ValueError(f"train_labels must be one of {TRAIN_LABELS}, got {train_labels!r}")
    soft = train_labels == "soft"
    bench_name = al_bench.METHODS[label][0]
    K = _parse_annotations(key)[3]
    patch_benchmark(key, K)
    cfg = make_cfg(label, key, seed, epochs, workers, train_labels=train_labels)
    if bench_name == "batchensemble":
        # recipe batch 32 // 10 members = 3 would starve BatchNorm; use 8 images x 10 members
        # (80 tiled images per step, fits a 16 GB V100 at 224 px).
        cfg.batch_size = 8
    train_rows, val_rows = np.asarray(train_rows, dtype=np.int64), np.asarray(val_rows, dtype=np.int64)
    fit_seed = dseed("dcic-bench-fit", label, key, seed, tag)
    train_loader = make_loader(key, train_rows, train=True, batch_size=int(cfg.batch_size), workers=workers,
                               seed=dseed("dcic-bench-shuffle", key, seed, tag), soft_targets=soft)
    val_loader = make_loader(key, val_rows, train=False, batch_size=64, workers=workers, soft_targets=soft)
    bench_train._rebuild_subensemble_loaders = lambda _c, _i: (train_loader, val_loader)
    soft_counts = None
    if soft:
        import dcic_soft_labels  # noqa: PLC0415  (bridge/, on sys.path via _HERE)
        soft_counts = dcic_soft_labels.soft_class_counts(_parse_annotations(key)[1], train_rows)
        dcic_soft_labels.install(bench_train, bench_tf, bench_builders, class_counts=soft_counts)
    bench_utils.set_seed(fit_seed)
    ctx = BuildContext(base_model_name="tv_resnet18", model_type="logit_classifier", num_classes=K,
                       pretrained=False, train_loader=train_loader)
    model = build_model(cfg.method.name, bench_train._build_method_kwargs(cfg), ctx)
    bench_train._move_to_device(model, DEVICE)
    train_kwargs = bench_train._build_train_kwargs(cfg)
    run = wandb.init(mode="disabled", project="dcic_bench")
    t0 = time.time()
    if bench_name == "subensemble":
        train_subensemble_cached(model, key, K, train_rows, val_rows, cfg, run, train_kwargs, workers, seed,
                                 soft_targets=soft)
    else:
        bench_train.train_model(model, train_loader, val_loader, cfg, DEVICE, run, train_kwargs)
    summary = {k: v for k, v in dict(run.summary).items()} if hasattr(run, "summary") else {}
    run.finish()
    model.eval()
    info = {"n_train": int(len(train_rows)), "n_val": int(len(val_rows)), "K": K,
            "train_wall_s": time.time() - t0,
            "run_summary": {k: v for k, v in summary.items() if isinstance(v, (int, float, bool, str))}}
    if soft:  # only annotator-distribution runs record the label keys in meta.json
        info.update({"train_labels": "soft", "val_labels": "soft",
                     "postnet_class_counts": soft_counts if bench_name == "posterior_network" else None})
    print(f"    [{label} {key} s{seed} {tag}] trained in {time.time() - t0:.0f}s ({info['n_train']} train imgs)", flush=True)
    return model, cfg, info


# --------------------------------------------------------------------------
# prediction / views
# --------------------------------------------------------------------------
def to_nks(out, batch_size: int, K: int) -> np.ndarray:
    tensor = out.tensor if hasattr(out, "tensor") else out
    if hasattr(tensor, "logits"):
        arr = tensor.logits
    elif hasattr(tensor, "log_probabilities"):
        arr = tensor.log_probabilities
    elif hasattr(tensor, "probabilities"):
        arr = torch.log(tensor.probabilities.clamp_min(LOG_EPS))
    elif torch.is_tensor(tensor):
        arr = tensor
    else:
        raise TypeError(f"cannot extract array from {type(tensor)}")
    arr = arr.detach().float()
    if arr.ndim == 2:
        arr = arr.unsqueeze(2)
    if arr.shape[0] != batch_size:
        raise RuntimeError(f"batch axis mismatch: {tuple(arr.shape)} vs B={batch_size}")
    sample_dim = getattr(out, "sample_dim", None)
    if sample_dim is None:
        sample_dim = getattr(out, "sample_axis", 2)
    if sample_dim in (1,):
        arr = arr.movedim(1, 2)
    elif sample_dim not in (2, -1):
        raise RuntimeError(f"unexpected sample_dim {sample_dim} shape {tuple(arr.shape)}")
    if arr.shape[1] != K:
        raise RuntimeError(f"class axis mismatch: {tuple(arr.shape)} vs K={K}")
    return arr.cpu().numpy().astype(np.float32)


@torch.no_grad()
def predict_rows(label: str, model, key: str, idx: np.ndarray, K: int, seed: int, tag: str, workers: int) -> dict:
    schema, rep_kwargs = al_bench.METHODS[label][1], al_bench.METHODS[label][2]
    model.eval()
    bench_utils.set_seed(dseed("dcic-bench-predict", label, key, seed, tag))
    rep = representer(model, **rep_kwargs)
    chunks = []
    for x, _ in make_loader(key, idx, train=False, batch_size=64, workers=workers):
        out = rep.predict(x.to(DEVICE, non_blocking=True))
        if schema == "logits_nks":
            chunks.append(to_nks(out, x.shape[0], K))
        else:
            a = out.alphas if hasattr(out, "alphas") else out.tensor.alphas
            chunks.append(a.detach().float().cpu().numpy())
    arr = np.concatenate(chunks, axis=0)
    if schema == "logits_nks":
        return {"logits": arr}
    alpha = arr.astype(np.float32)
    return {"alpha": alpha, "evidence": (alpha.sum(axis=1) - alpha.shape[1]).astype(np.float32)}


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    """AUROC with pos scored higher = better (tie-averaged ranks)."""
    x = np.concatenate([neg, pos]).astype(np.float64)
    try:
        from scipy.stats import rankdata  # noqa: PLC0415
        r = rankdata(x)
    except Exception:  # noqa: BLE001
        order = np.argsort(x, kind="mergesort")
        r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    n_pos, n_neg = len(pos), len(neg)
    return float((r[n_neg:].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True, choices=LABELS)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-root", type=pathlib.Path, default=None,
                    help="default: runs_dcic (majority) | runs_dcic_labels (soft)")
    ap.add_argument("--train-labels", choices=TRAIN_LABELS, default="majority",
                    help="training AND validation targets: majority = argmax vote (one label per image), "
                         "soft = normalised vote histogram")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-ood", action="store_true")
    args = ap.parse_args()
    label, key, seed, W = args.label, args.dataset, args.seed, args.num_workers
    epochs = 2 if args.smoke else args.epochs
    out_root = args.out_root if args.out_root is not None else OUT_ROOT[args.train_labels]
    # --smoke (2 epochs, a few images) never skips, while stage 2 skips runs that have metrics; in a production root
    # it would replace that cell's predictions, views.json and model.pt and keep the old metrics.
    if args.smoke and out_root.resolve() in {p.resolve() for p in OUT_ROOT.values()}:
        raise SystemExit(f"--smoke would overwrite production runs under {out_root}; "
                         "pass --out-root (sbatch: OUT_ROOT=...) pointing to a scratch root")
    run_dir = out_root / run_name(label, key, seed, args.train_labels)
    if (run_dir / "views.json").exists() and not args.smoke:
        meta = run_dir / "meta.json"
        if meta.exists() and json.loads(meta.read_text()).get("smoke"):
            raise SystemExit(f"{run_dir} holds a --smoke run; move it away before the production run")
        print(f"exists, skip: {run_dir}")
        return 0
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    model, cfg, test_idx, info = fit(label, key, seed, epochs, W, args.smoke, train_labels=args.train_labels)
    K = info["K"]
    payload = predict_rows(label, model, key, test_idx, K, seed, "test", W)
    eu, tu, mean = al_bench.scores_from_payload(payload)
    p_star = _parse_annotations(key)[1][test_idx]
    hard = p_star.argmax(axis=1)
    pred = mean.argmax(axis=1)
    correct = pred == hard
    acc = float(correct.mean())
    n = len(test_idx)
    np.savez_compressed(run_dir / "predictions.npz", **payload, indices=np.arange(n, dtype=np.int64))
    fork_cfg = {"dataset": dataset_cfg(key), "method": al_bench.method_cfg_for_fork(label, payload), "seed": int(seed)}
    if args.train_labels == "soft":  # stage 2 reads only 'dataset' and 'method'; train_labels marks the protocol
        fork_cfg["train_labels"] = "soft"
    (run_dir / "config.yaml").write_text(yaml.safe_dump(fork_cfg, sort_keys=True))
    torch.save({"model_state_dict": bench_train._get_state_dict(model),
                "config": OmegaConf.to_container(cfg, resolve=True)}, run_dir / "model.pt")
    views = {"label": label, "dataset": key, "seed": seed, "n_test": int(n), "accuracy": acc,
             "sp_auroc_eu": auroc(eu[correct], eu[~correct]) if 0 < correct.sum() < n else None,
             "sp_auroc_tu": auroc(tu[correct], tu[~correct]) if 0 < correct.sum() < n else None,
             "eu_mean": float(eu.mean()), "tu_mean": float(tu.mean()), "ood": {}}
    if not args.no_ood:
        for other in DATASETS:
            if other == key:
                continue
            _f, _tr, o_idx = fold_split(other, seed)
            if args.smoke:
                o_idx = o_idx[:64]
            po = predict_rows(label, model, other, o_idx, K, seed, f"ood-{other}", W)
            eu_o, tu_o, _ = al_bench.scores_from_payload(po)
            views["ood"][other] = {"n_ood": int(len(o_idx)), "auroc_eu": auroc(eu, eu_o),
                                   "auroc_tu": auroc(tu, tu_o), "eu_ood_mean": float(eu_o.mean())}
        if views["ood"]:
            views["ood_auroc_eu_mean"] = float(np.mean([v["auroc_eu"] for v in views["ood"].values()]))
            views["ood_auroc_tu_mean"] = float(np.mean([v["auroc_tu"] for v in views["ood"].values()]))
    recipe = ("torchvision resnet18 ImageNet init, AdamW 3e-4 wd 1e-4 (bayesian wd 0), batch 32 "
              "(BE 32//10), cosine, 100 epochs, early stop patience 20 on 10% val of non-test folds, "
              "hard argmax labels, AMP, grad clip 1.0, hflip, 224px")
    if args.train_labels == "soft":  # only annotator-distribution runs record train_labels in views.json
        views["train_labels"] = "soft"
        recipe = ("torchvision resnet18 ImageNet init, AdamW 3e-4 wd 1e-4 (bayesian wd 0), batch 32 "
                  "(BE 8 x 10 members), cosine, 100 epochs, early stop patience 20 on 10% val of non-test "
                  "folds, SOFT labels (normalised vote histograms) for train and val (soft val loss for "
                  "early stopping), PostNet soft class counts, AMP, grad clip 1.0, hflip, 224px")
    (run_dir / "views.json").write_text(json.dumps(views, indent=1))
    (run_dir / "meta.json").write_text(json.dumps({
        "built_by": "bridge/dcic_bench.py (benchmark-native DCIC panel)", "label": label, "dataset": key,
        "seed": seed, "smoke": bool(args.smoke), "epochs": epochs, "test_accuracy": acc, **info,
        "recipe": recipe,
        "total_wall_s": time.time() - t0}, indent=1, default=str))
    print(f"DONE {run_dir.name}: acc {acc:.4f} sp_eu {views['sp_auroc_eu']} "
          f"ood_eu {views.get('ood_auroc_eu_mean')} ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
