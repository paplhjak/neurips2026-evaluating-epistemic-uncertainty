"""Benchmark-native active-learning arms on CIFAR-10 (regret on CIFAR-10H).

Each round the method is trained from scratch on the labeled subset with the probly benchmark's own training loop
(``probly_benchmark.train.train_model``, the code path that produced the W&B CIFAR-10 checkpoint pool), the unlabeled
pool is scored with the method's own epistemic (EU) or total (TU) uncertainty through the representer API, and every
round model is exported as a fork-schema ``predictions.npz`` on the CIFAR-10 test set, so that the fork-of-record's
``compute_decomposition`` and ``compute_metrics`` stages evaluate the CIFAR-10H regret unchanged (as for
``extended_bridge.py`` in the static evaluation).

Runs inside the benchmark environment only:
    PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python bridge/al_bench.py --arm A --seed S ...
There is no import from the fork (the two probly versions must not share a process); the only file of the fork used
is the canonical CIFAR-10 pickle directory, read through a copy of the fork's MD5-free dataset class, so that the pool
indices are identical to those of every other arm.

Protocol (as al_experiment.py):
- pool = the fork's CIFAR10NoMD5 training order; initial labeled set and candidate pool seeded by
  blake2b("al-pool", seed); +acq_size per round, retraining from scratch.
- the round-0 model per (method, seed) is trained once, cached under al/prod/shared/, and shared by the arms of that
  method.
- training recipe = the resolved config of the pool checkpoint (epochs 200, SGD 0.1/0.9/5e-4, cosine, batch 128 (12
  for BatchEnsemble), AMP, gradient clipping 1.0, val_split 0.1 within the labeled set, best-validation-loss
  selection), with only the seed and the worker counts overridden.
- torch.compile is skipped (it affects speed only).

Arms: <label>_eu, <label>_tu (and the aleatoric, total and loss-specific variants of all_scores and scores_for_loss)
for label in
  sngp batchensemble het_net bayesian subensemble postnet natpn
  mc_dropout_p05 dropconnect_p05
Writes al/prod/<arm>_seed<s>_n<init>+<acq>x<rounds>_e<epochs>/curve.json and the regret run dirs
al/regret/20260725_al_<arm>_seed<s>_r<round>/.
"""

from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import hashlib
import json
import os
import pathlib
import pickle
import sys
import time
from typing import Any

import numpy as np
import torch
import torchvision
import torchvision.transforms.v2 as T
import yaml
from omegaconf import OmegaConf

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

import wandb  # noqa: E402

from probly.representer import representer  # noqa: E402
from probly_benchmark import train as bench_train  # noqa: E402
from probly_benchmark import utils as bench_utils  # noqa: E402
from probly_benchmark.builders import BuildContext, build_model  # noqa: E402

HOME = pathlib.Path.home()
ARCHIVE = eueval_paths.PROBLY_RECORD
REB = eueval_paths.WORKDIR
CIFAR_ROOT = str(ARCHIVE / "data/cifar10h")
DATE = "20260725"  # run-dir prefix shared by every AL regret dir (aggregators glob it)
S_STOCH = 20       # stochastic samples for EU/TU scoring and for predictions.npz
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NORM = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
TRAIN_TF = T.Compose([
    T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
    T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(*NORM),
])
EVAL_TF = T.Compose([
    T.Resize((32, 32), antialias=True),
    T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(*NORM),
])

#: arm label -> (benchmark method name, output schema, representer kwargs, static-panel method name)
METHODS: dict[str, tuple[str, str, dict[str, Any], str]] = {
    "sngp":           ("sngp",                      "logits_nks", {"num_samples": S_STOCH}, "sngp"),
    "batchensemble":  ("batchensemble",             "logits_nks", {},                       "batchensemble"),
    "het_net":        ("het_net",                   "logits_nks", {"num_samples": S_STOCH}, "het_net"),
    "bayesian":       ("bayesian",                  "logits_nks", {"num_samples": S_STOCH}, "bayesian"),
    "subensemble":    ("subensemble",               "logits_nks", {},                       "subensemble"),
    "postnet":        ("posterior_network",         "evidential_alpha", {},                 "postnet"),
    "natpn":          ("natural_posterior_network", "evidential_alpha", {},                 "natpn"),
    "mc_dropout_p05": ("dropout",                   "logits_nks", {"num_samples": S_STOCH}, "mc_dropout_p05"),
    "dropconnect_p05": ("dropconnect",              "logits_nks", {"num_samples": S_STOCH}, "dropconnect"),
}
LOG_EPS = float(np.finfo(np.float32).tiny)


# --------------------------------------------------------------------------
# vendored from the fork (experiments/epistemic_eval/datasets/cifar10_canonical.py)
# --------------------------------------------------------------------------
class CIFAR10NoMD5(torchvision.datasets.CIFAR10):
    """torchvision CIFAR10 without MD5 verification (fork's canonical pickles)."""

    def __init__(self, root, train=True, transform=None, target_transform=None):
        super().__init__(root=str(root), train=train, transform=transform,
                         target_transform=target_transform, download=False)

    def _check_integrity(self) -> bool:
        base = pathlib.Path(self.root) / self.base_folder
        expected = [name for name, _md5 in (self.train_list + self.test_list)]
        expected.append(self.meta["filename"])
        return all((base / f).is_file() for f in expected)

    def _load_meta(self) -> None:
        path = os.path.join(self.root, self.base_folder, self.meta["filename"])
        with open(path, "rb") as infile:
            data = pickle.load(infile, encoding="latin1")
            self.classes = data[self.meta["key"]]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}


def dseed(*parts) -> int:
    """Deterministic cross-process seed (identical to al_experiment.dseed)."""
    b = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(b, "big") % (2**31)


# --------------------------------------------------------------------------
# config: the pool checkpoint's resolved config for this method
# --------------------------------------------------------------------------
def load_pool_config(bench_name: str) -> dict:
    """Resolved training config stored in the method's seed-1 CIFAR-10 pool checkpoint."""
    cands = sorted((REB / "artifacts").glob(f"{bench_name}_resnet18_cifar10_1_v*/*.pt"))
    if not cands:
        raise FileNotFoundError(f"no pool artifact for {bench_name} under {REB / 'artifacts'}")
    blob = torch.load(cands[-1], map_location="cpu", weights_only=False)
    cfg = dict(blob["config"])
    return cfg


def make_cfg(bench_name: str, epochs: int, seed: int, num_workers: int):
    cfg = load_pool_config(bench_name)
    cfg["epochs"] = int(epochs)
    cfg["seed"] = int(seed)
    cfg["num_workers"] = int(num_workers)
    cfg["pin_memory"] = True
    cfg["persistent_workers"] = False
    cfg["save_to_disk"] = False
    cfg["wandb"] = {"enabled": False, "entity": "probly", "project": "al_bench"}
    cfg.setdefault("early_stopping", {"patience": 0})
    cfg.setdefault("cal_split", 0.0)
    return OmegaConf.create(cfg)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def make_loaders(labeled_idx: np.ndarray, split_seed: int, batch_size: int, num_workers: int):
    """(train, val) loaders over the labeled subset: 90/10 split within it (pool recipe: val_split 0.1)."""
    ds_train = CIFAR10NoMD5(CIFAR_ROOT, train=True, transform=TRAIN_TF)
    ds_val = CIFAR10NoMD5(CIFAR_ROOT, train=True, transform=EVAL_TF)
    labeled_idx = np.sort(np.asarray(labeled_idx, dtype=np.int64))
    n = len(labeled_idx)
    val_size = max(1, int(0.1 * n))
    perm = np.random.default_rng(split_seed).permutation(n)
    val_rows, train_rows = labeled_idx[perm[:val_size]], labeled_idx[perm[val_size:]]
    gen = torch.Generator().manual_seed(split_seed)
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds_train, train_rows.tolist()), batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=False,
        generator=gen, persistent_workers=False)
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds_val, val_rows.tolist()), batch_size=256,
        shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=False)
    return train_loader, val_loader


def eval_loader(idx: np.ndarray, train_split: bool, num_workers: int, batch_size: int = 500):
    ds = CIFAR10NoMD5(CIFAR_ROOT, train=train_split, transform=EVAL_TF)
    return torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, np.asarray(idx, dtype=np.int64).tolist()),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)


# --------------------------------------------------------------------------
# train
# --------------------------------------------------------------------------
def fit(label: str, labeled_idx: np.ndarray, seed: int, rnd: int, epochs: int, num_workers: int):
    bench_name = METHODS[label][0]
    cfg = make_cfg(bench_name, epochs, seed, num_workers)
    # The pool checkpoint config already stores the member-divided BatchEnsemble batch size (128 // 10 = 12); dividing
    # again (as train.py's _adjust_batch_size_for_method does on the raw recipe) gives batch 1 and collapses
    # BatchNorm. Guard: adjust only if unadjusted.
    if bench_name == "batchensemble" and int(cfg.batch_size) >= 64:
        bench_train._adjust_batch_size_for_method(cfg)
    if bench_name == "batchensemble" and int(cfg.batch_size) < 4:
        raise RuntimeError(f"batchensemble batch_size {cfg.batch_size} too small (double adjustment?)")
    fit_seed = dseed("al-bench-fit", label, seed, rnd)
    split_seed = dseed("al-bench-split", label, seed, rnd)
    train_loader, val_loader = make_loaders(labeled_idx, split_seed, int(cfg.batch_size), num_workers)

    # Subensemble rebuilds its loaders per head from the FULL dataset in the
    # benchmark; in AL every head must see the labeled subset only.
    bench_train._rebuild_subensemble_loaders = lambda _cfg, _i: make_loaders(
        labeled_idx, split_seed, int(cfg.batch_size), num_workers)
    # torch.compile is a speed-only feature of the benchmark loop; skipped here.
    bench_train._maybe_compile_forward = lambda _m, _d: None

    bench_utils.set_seed(fit_seed)
    ctx = BuildContext(base_model_name=cfg.base_model, model_type=cfg.model_type,
                       num_classes=10, pretrained=bool(cfg.pretrained), train_loader=train_loader)
    model = build_model(cfg.method.name, bench_train._build_method_kwargs(cfg), ctx)
    bench_train._move_to_device(model, DEVICE)
    train_kwargs = bench_train._build_train_kwargs(cfg)
    run = wandb.init(mode="disabled", project="al_bench")
    t0 = time.time()
    bench_train.train_model(model, train_loader, val_loader, cfg, DEVICE, run, train_kwargs)
    run.finish()
    print(f"    [{label} r{rnd} s{seed}] trained on {len(labeled_idx)} labels in {time.time() - t0:.0f}s",
          flush=True)
    model.eval()
    return model, cfg


def save_ckpt(model, cfg, path: pathlib.Path, extra: dict) -> None:
    blob = {"model_state_dict": bench_train._get_state_dict(model),
            "config": OmegaConf.to_container(cfg, resolve=True), "al": extra}
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def load_ckpt(path: pathlib.Path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model, cfg = bench_utils._build_uncalibrated_model_from_checkpoint(blob, DEVICE)
    return model, OmegaConf.create(cfg)


# --------------------------------------------------------------------------
# predict / score (as extended_bridge.py)
# --------------------------------------------------------------------------
def to_nks(out, batch_size: int) -> np.ndarray:
    """Normalize a representer output to (B, K, S) float32 log-space."""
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
    if arr.ndim == 2:  # deterministic single output -> S=1
        arr = arr.unsqueeze(2)
    if arr.shape[0] != batch_size:
        raise RuntimeError(f"batch axis mismatch: {tuple(arr.shape)} vs B={batch_size}")
    sample_dim = getattr(out, "sample_dim", None)
    if sample_dim is None:
        sample_dim = getattr(out, "sample_axis", 2)
    if sample_dim in (1,):
        arr = arr.movedim(1, 2)
    elif sample_dim in (2, -1):
        pass
    else:
        raise RuntimeError(f"unexpected sample_dim {sample_dim} shape {tuple(arr.shape)}")
    if arr.shape[1] != 10:
        raise RuntimeError(f"class axis mismatch after normalize: {tuple(arr.shape)}")
    return arr.cpu().numpy().astype(np.float32)


@torch.no_grad()
def predict(label: str, model, loader, seed: int, key: tuple) -> dict:
    """Fork-schema prediction payload over ``loader`` (row order = loader order)."""
    schema, rep_kwargs = METHODS[label][1], METHODS[label][2]
    model.eval()
    bench_utils.set_seed(dseed("al-bench-predict", label, seed, *key))
    rep = representer(model, **rep_kwargs)
    chunks = []
    for x, _ in loader:
        out = rep.predict(x.to(DEVICE, non_blocking=True))
        if schema == "logits_nks":
            chunks.append(to_nks(out, x.shape[0]))
        else:
            a = out.alphas if hasattr(out, "alphas") else out.tensor.alphas
            chunks.append(a.detach().float().cpu().numpy())
    arr = np.concatenate(chunks, axis=0)
    if schema == "logits_nks":
        return {"logits": arr}
    alpha = arr.astype(np.float32)
    return {"alpha": alpha, "evidence": (alpha.sum(axis=1) - alpha.shape[1]).astype(np.float32)}


def _entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)


def scores_from_payload(payload: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(eu, tu, mean_probs) from a fork-schema payload; higher = more uncertain."""
    if "logits" in payload:
        logp = payload["logits"].astype(np.float64)              # (n, K, S)
        logp = logp - logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        p /= p.sum(axis=1, keepdims=True)
        mean = p.mean(axis=2)
        tu = _entropy(mean)
        eu = tu - _entropy(p.transpose(0, 2, 1).reshape(-1, p.shape[1])).reshape(p.shape[0], p.shape[2]).mean(axis=1)
        return eu, tu, mean
    alpha = payload["alpha"].astype(np.float64)
    alpha0 = alpha.sum(axis=1)
    mean = alpha / alpha0[:, None]
    return alpha.shape[1] / alpha0, _entropy(mean), mean



def top_k_random_ties(score: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Indices of the k highest scores; exact ties broken by a seeded random order.

    np.argsort alone breaks ties by position, which would bias acquisition
    toward low pool indices for scores with many exact duplicates (e.g.
    float32 evidence of PostNet/NatPN).
    """
    jitter = np.random.default_rng(seed).permutation(len(score))
    order = np.lexsort((jitter, -np.asarray(score, dtype=np.float64)))
    return order[:k]


def all_scores(payload: dict) -> dict:
    """{"eu","tu","au","tot"} acquisition scores (higher = more uncertain).

    logits_nks: eu = mutual information, tu = H(mean) (= aleatoric + epistemic),
                au = expected entropy = tu - eu, tot = tu.
    evidential_alpha: eu = K/alpha0, tu = H(alpha/alpha0) (the definition of the "_tu" arms, which is the fork's
                aleatoric estimate), au = H(mean), tot = H(mean) + K/alpha0 (aleatoric + epistemic, the fork's total).
    """
    eu, tu, mean = scores_from_payload(payload)
    if "logits" in payload:
        return {"eu": eu, "tu": tu, "au": tu - eu, "tot": tu}
    return {"eu": eu, "tu": tu, "au": tu, "tot": tu + eu}


LOSS_SUFFIX = {"zo": "zero_one", "br": "brier"}


def scores_for_loss(payload: dict, loss: str) -> dict:
    """Loss-specific (eu, au, tu = au + eu) acquisition scores, the fork's decompositions.

    logits_nks (S posterior samples p_s, mean m):
      cross_entropy: tu = H(m), au = mean_s H(p_s), eu = tu - au (mutual information)
      zero_one:      tu = 1 - max m, au = mean_s (1 - max p_s), eu = tu - au
      brier:         tu = 1 - ||m||^2, au = mean_s (1 - ||p_s||^2), eu = mean_s ||p_s - m||^2
    evidential_alpha (Dirichlet mean m, alpha0): eu = K / alpha0 for every loss;
      au = H(m) | 1 - max m | 1 - ||m||^2; tu = au + eu.
    """
    if "logits" in payload:
        logp = payload["logits"].astype(np.float64)
        logp = logp - logp.max(axis=1, keepdims=True)
        p = np.exp(logp)
        p /= p.sum(axis=1, keepdims=True)                     # (n, K, S)
        m = p.mean(axis=2)
        if loss == "cross_entropy":
            tu = _entropy(m)
            au = -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1).mean(axis=1)
            eu = tu - au
        elif loss == "zero_one":
            tu = 1.0 - m.max(axis=1)
            au = (1.0 - p.max(axis=1)).mean(axis=1)
            eu = tu - au
        elif loss == "brier":
            tu = 1.0 - (m * m).sum(axis=1)
            au = (1.0 - (p * p).sum(axis=1)).mean(axis=1)
            c = p - m[:, :, None]
            eu = (c * c).sum(axis=1).mean(axis=1)
        else:
            raise ValueError(loss)
        return {"eu": np.maximum(eu, 0.0), "au": au, "tu": tu}
    alpha = payload["alpha"].astype(np.float64)
    alpha0 = alpha.sum(axis=1)
    m = alpha / alpha0[:, None]
    eu = alpha.shape[1] / alpha0
    au = {"cross_entropy": _entropy(m), "zero_one": 1.0 - m.max(axis=1), "brier": 1.0 - (m * m).sum(axis=1)}[loss]
    return {"eu": eu, "au": au, "tu": au + eu}


def parse_arm(arm: str) -> tuple[str, str, str | None]:
    """'<label>_<notion>[_zo|_br]' -> (label, notion, loss or None for the log-loss arms)."""
    loss = None
    for suf, name in LOSS_SUFFIX.items():
        if arm.endswith("_" + suf):
            arm, loss = arm[: -len(suf) - 1], name
    label, notion = arm.rsplit("_", 1)
    return label, notion, loss


def method_cfg_for_fork(label: str, payload: dict) -> dict:
    """The ``method`` block the fork's decomposition/metrics stages dispatch on."""
    schema = METHODS[label][1]
    if schema == "logits_nks":
        return {"name": METHODS[label][3], "output_schema": "logits_nks",
                "n_samples": int(payload["logits"].shape[2]),
                "method_module": "experiments.epistemic_eval.methods.mc_dropout",
                "al_bench_native": True}
    return {"name": METHODS[label][3], "output_schema": "evidential_alpha",
            "method_module": "experiments.epistemic_eval.methods.evidential_classification",
            "al_bench_native": True}


REGRET_ROOT = REB / "al/regret"


def write_regret_run(label: str, arm: str, seed: int, rnd: int, payload: dict, n_labeled: int,
                     dataset_cfg: dict, test_acc: float) -> pathlib.Path:
    run_dir = REGRET_ROOT / f"{DATE}_al_{arm}_seed{seed}_r{rnd}"
    run_dir.mkdir(parents=True, exist_ok=True)
    n = next(iter(payload.values())).shape[0]
    np.savez_compressed(run_dir / "predictions.npz", **payload, indices=np.arange(n, dtype=np.int64))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(
        {"dataset": dataset_cfg, "method": method_cfg_for_fork(label, payload), "seed": int(seed)},
        sort_keys=True))
    (run_dir / "meta.json").write_text(json.dumps({
        "built_by": "bridge/al_bench.py (benchmark-native AL arm)",
        "strategy": arm, "round": rnd, "seed": seed, "n_labeled": int(n_labeled),
        "test_accuracy": test_acc, "note": "date prefix is the AL study's shared run-dir prefix, "
        "not the creation date"}, indent=1))
    return run_dir


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    global DATE, REGRET_ROOT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, help="<label>_eu | <label>_tu")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init-size", type=int, default=1000)
    ap.add_argument("--acq-size", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-root", type=pathlib.Path, default=REB / "al/prod")
    ap.add_argument("--regret-prefix", default=DATE)
    ap.add_argument("--regret-root", type=pathlib.Path, default=REGRET_ROOT)
    args = ap.parse_args()

    DATE = args.regret_prefix
    REGRET_ROOT = args.regret_root
    label, score_key, acq_loss = parse_arm(args.arm)
    if label not in METHODS or score_key not in ("eu", "tu", "au", "tot"):
        raise SystemExit(f"unknown arm {args.arm}; labels: {sorted(METHODS)}")
    if acq_loss and score_key == "tot":
        raise SystemExit("use _tu for the loss-specific total arms (tu = au + eu)")
    arm = args.arm
    out = args.out_root / f"{arm}_seed{args.seed}_n{args.init_size}+{args.acq_size}x{args.rounds}_e{args.epochs}"
    out.mkdir(parents=True, exist_ok=True)
    dataset_cfg = yaml.safe_load(
        (ARCHIVE / "experiments/epistemic_eval/configs/datasets/cifar10h.yaml").read_text())
    t0 = time.time()

    rng = np.random.default_rng(dseed("al-pool", args.seed))
    perm = rng.permutation(50000)
    labeled = np.sort(perm[:args.init_size])
    pool = np.sort(perm[args.init_size:])
    test_idx = np.arange(10000, dtype=np.int64)
    test_labels = np.asarray(CIFAR10NoMD5(CIFAR_ROOT, train=False).targets, dtype=np.int64)

    def evaluate_round(model, rnd, n_labeled):
        payload = predict(label, model, eval_loader(test_idx, False, args.num_workers),
                          args.seed, ("test", rnd))
        _, _, mean = scores_from_payload(payload)
        acc = float((mean.argmax(1) == test_labels).mean())
        write_regret_run(label, arm, args.seed, rnd, payload, n_labeled, dataset_cfg, acc)
        return acc

    # ---- round 0: per-(method, seed) cache shared by the EU and TU arms ----
    cache = args.out_root / "shared" / f"bench_{label}_round0_seed{args.seed}_n{args.init_size}_e{args.epochs}.pt"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        model, cfg = load_ckpt(cache)
        print(f"round 0: loaded cached {cache.name}", flush=True)
    else:
        print(f"round 0: training {label} on {len(labeled)} labels", flush=True)
        model, cfg = fit(label, labeled, args.seed, 0, args.epochs, args.num_workers)
        save_ckpt(model, cfg, cache, {"round": 0, "seed": args.seed, "n_labeled": int(len(labeled)),
                                      "label": label})
    acc0 = evaluate_round(model, 0, len(labeled))
    curve = [{"round": 0, "n_labeled": int(len(labeled)), "test_acc": acc0, "wall_s": time.time() - t0}]
    print(f"round 0 ({arm}): acc {acc0:.4f}", flush=True)

    for rnd in range(1, args.rounds + 1):
        t_r = time.time()
        payload = predict(label, model, eval_loader(pool, True, args.num_workers), args.seed, ("pool", rnd))
        eu, tu, _ = scores_from_payload(payload)
        score = (scores_for_loss(payload, acq_loss)[score_key] if acq_loss else all_scores(payload)[score_key])
        if not np.all(np.isfinite(score)):
            raise RuntimeError(f"non-finite {score_key} scores at round {rnd}")
        shp = next(iter(payload.values())).shape
        print(f"    scores r{rnd}: payload {shp}  eu mean {eu.mean():.4f} sd {eu.std():.4f} "
              f"uniq {len(np.unique(np.round(eu, 6)))}  tu mean {tu.mean():.4f} sd {tu.std():.4f}  "
              f"spearman(eu,tu) {np.corrcoef(np.argsort(np.argsort(eu)), np.argsort(np.argsort(tu)))[0, 1]:+.3f}",
              flush=True)
        acq = pool[top_k_random_ties(score, args.acq_size, dseed("al-bench-ties", arm, args.seed, rnd))]
        labeled = np.sort(np.concatenate([labeled, acq]))
        pool = np.sort(np.setdiff1d(pool, acq, assume_unique=True))
        del model
        torch.cuda.empty_cache()
        model, cfg = fit(label, labeled, args.seed, rnd, args.epochs, args.num_workers)
        save_ckpt(model, cfg, out / f"round{rnd}_model.pt",
                  {"strategy": arm, "round": rnd, "seed": args.seed, "n_labeled": int(len(labeled))})
        np.save(out / f"round{rnd}_acquired.npy", acq)
        acc = evaluate_round(model, rnd, len(labeled))
        curve.append({"round": rnd, "n_labeled": int(len(labeled)), "test_acc": acc,
                      "wall_s": time.time() - t_r})
        print(f"round {rnd} ({arm}): n={len(labeled)} acc {acc:.4f} ({time.time() - t_r:.0f}s)", flush=True)

    (out / "curve.json").write_text(json.dumps({
        "strategy": arm, "seed": args.seed, "init_size": args.init_size, "acq_size": args.acq_size,
        "rounds": args.rounds, "epochs": args.epochs, "curve": curve, "total_wall_s": time.time() - t0,
        "learner": f"benchmark-native {METHODS[label][0]} (probly_benchmark.train.train_model, pool recipe)",
        "score": (f"{score_key} under the {acq_loss} decomposition (tu = au + eu)" if acq_loss else
                  {"eu": "mutual information / K/alpha0", "tu": "entropy of the predictive mean",
                   "au": "aleatoric: expected entropy (sampling) / entropy of the mean (Dirichlet)",
                   "tot": "aleatoric + epistemic (fork decomposition total)"}[score_key]),
        "acquisition_loss": acq_loss or "cross_entropy",
        "stopping_rule": "pool recipe: fixed 200 epochs, best-val-loss state on a 10% split of the "
                         "labeled set (same asymmetry vs the fixed-epoch plain arms as the native arms)",
        "index_provenance": "CIFAR10NoMD5 train ordering (non-canonical), root " + CIFAR_ROOT,
    }, indent=1))
    print(f"DONE {out} total {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
