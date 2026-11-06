"""APPA-REAL heads on upstream probly: shared building blocks and a fixed-epoch training script.

Upstream probly (github.com/pwhofman/probly at 9b35ae48, unmodified): every method is built with
probly_benchmark.builders.build_model and trained with probly_benchmark.train.train_model, except SWAG, for which
upstream has no benchmark recipe (probly.method.swag; recipe below). The adapters below rebind names inside this process
only; the checkout is not modified. appa_bench2.py, which trains the paper's runs, imports the base networks, the
soft-target adapters, data loading and the output writers of this module.

Data and recipe of the script: cached ResNet-101 features (appa/feat/{train,test}.npz, 2048-d), targets the annotator
distribution over the integer ages 0..100 (K = 101) for every method, no validation split, AdamW lr 1e-3, wd 1e-4,
batch 128, 50 epochs, cosine schedule, final-epoch state (early stopping off). Benchmark-loop defaults kept: gradient
clipping at 1.0; no AMP and no torch.compile (CPU). Base network ``appa_mlp``: Linear(2048, 128) -> ReLU -> Dropout(p)
-> Linear(128, 101); p = 0.1, and p = 0 under MC-Dropout and DropConnect (p = 0.5), which insert their own dropout.
``appa_mlp_encoder`` (SubEnsemble, PostNet, NatPN): the same without the last Linear, 128-d output.

Method parameters: the upstream method configs (src/probly_benchmark/configs/method/<name>.yaml), with MFVI's
use_base_weights set to false and its weight decay to 0. Prediction samples: 20 for the sampling methods, the 10
members or heads for BatchEnsemble and SubEnsemble, 30 for SWAG. HetNet predicts one distribution (upstream averages
its noise samples inside the layer), so it is written with S = 1. PostNet and NatPN write Dirichlet concentrations
(schema evidential_alpha).

SWAG (probly.method.swag, max_rank 20, scale 0.5, the sampler of swag.py): the base head is trained with the recipe
above (benchmark ``base`` method), then wrapped and trained for 40 more epochs with SGD at a constant lr (--swag-lr),
momentum 0.9, wd 1e-4, one collect_swag per epoch, 30 posterior samples.

Soft targets. The upstream functions that need integer labels are replaced as follows; integer targets still reach the
original code:
  train_funcs.postnet_loss            alpha[idx, y] needs int y        sum_k q_k (psi(a0) - psi(a_k)), entropy term unchanged
  train.train_epoch_batchensemble     targets.repeat(E) fails on 2-D   targets.repeat(E, 1) (member-major, = tile_inputs)
  builders._class_counts (PostNet)    counts need int labels           N_c = sum_i q_ic over the training rows
Unchanged because F.cross_entropy accepts probability targets: dropout, dropconnect, SNGP, SubEnsemble (warm-up and
heads), MFVI (elbo_loss), BatchEnsemble's criterion, and HetNet (upstream applies F.cross_entropy to log-probabilities,
which equals -sum_k q_k log p_k).

Outputs (the fork's run schema, so that compute_decomposition and appa_views read them unchanged):
  appa/runs/<tag>_main_<label>_appa_real_seed<s>/{config.yaml, predictions.npz, meta.json, model.pt}
  appa/ood_pred_<tag>/<run>/<set>/{config.yaml, predictions.npz}     one per OOD feature cache of appa/feat_ood
Gate: the test set is predicted twice with the same seed; the two predictions must agree exactly (sampling is seeded).

    PYTHONPATH=$EUEVAL_PROBLY_UPSTREAM/src $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python bridge/appa_bench.py --label sngp --seed 0
"""

from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import time

os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_SILENT", "true")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import wandb  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch import nn  # noqa: E402
from torch.distributions import Dirichlet  # noqa: E402
from torch.special import digamma  # noqa: E402

from probly.method.swag import collect_swag, swag  # noqa: E402
from probly.predictor import LogitDistributionPredictor  # noqa: E402
from probly.representer import representer  # noqa: E402
from probly_benchmark import builders as BB  # noqa: E402
from probly_benchmark import models as BM  # noqa: E402
from probly_benchmark import train as BT  # noqa: E402
from probly_benchmark import train_funcs as BTF  # noqa: E402
from probly_benchmark.builders import BuildContext, build_model  # noqa: E402

REB = pathlib.Path(f"{eueval_paths.WORKDIR}")
A = REB / "appa"
VENDOR = eueval_paths.PROBLY_UPSTREAM
CFG = A / "cfg" / "appa_real.yaml"
OOD_SETS = ("morph", "imagenet224", "places365", "imagenet", "laion_ood", "laion_id")
K, D, HIDDEN = 101, 2048, 128
DEVICE = torch.device("cpu")

# label -> (upstream method name, fork output schema, prediction samples or None, base dropout p, overrides)
METHODS: dict[str, tuple[str, str, int | None, float, dict]] = {
    "mc_dropout_p05": ("dropout", "logits_nks", 20, 0.0, {}),
    "dropconnect_p05": ("dropconnect", "logits_nks", 20, 0.0, {}),
    "bayesian": ("bayesian", "logits_nks", 20, 0.1, {"use_base_weights": False}),
    "batchensemble": ("batchensemble", "logits_nks", None, 0.1, {}),
    "subensemble": ("subensemble", "logits_nks", None, 0.1, {}),
    "sngp": ("sngp", "logits_nks", 20, 0.1, {}),
    "het_net": ("het_net", "logits_nks", None, 0.1, {}),
    "postnet": ("posterior_network", "evidential_alpha", None, 0.1, {}),
    "natpn": ("natural_posterior_network", "evidential_alpha", None, 0.1, {}),
    "swag": ("swag", "logits_nks", 30, 0.1, {"max_rank": 20, "scale": 0.5}),
}
LOG_EPS = float(np.finfo(np.float32).tiny)


def dseed(*parts) -> int:
    return int.from_bytes(hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=4).digest(), "big") & 0x7FFFFFFF


# ---------------------------------------------------------------------------------------------- base networks
_BASE_P = {"p": 0.1}
_ORIG_GET_BASE = BM.get_base_model


@LogitDistributionPredictor.register_factory
def _get_base_model(name, num_classes, pretrained=False, in_features=None, **kw):
    if name == "appa_mlp":
        return nn.Sequential(nn.Linear(D, HIDDEN), nn.ReLU(), nn.Dropout(_BASE_P["p"]), nn.Linear(HIDDEN, num_classes))
    if name == "appa_mlp_encoder":
        return nn.Sequential(nn.Linear(D, HIDDEN), nn.ReLU(), nn.Dropout(_BASE_P["p"]))
    return _ORIG_GET_BASE(name, num_classes, pretrained, in_features, **kw)


# ---------------------------------------------------------------------------------------------- soft-target adapters
_ORIG_POSTNET_LOSS = BTF.postnet_loss
_ORIG_BE_EPOCH = BT.train_epoch_batchensemble


def _soft(t: torch.Tensor) -> bool:
    return t.ndim == 2 and torch.is_floating_point(t)


def postnet_loss_soft(alpha, y, entropy_weight=1e-5, reduction="sum"):
    if not _soft(y):
        return _ORIG_POSTNET_LOSS(alpha, y, entropy_weight=entropy_weight, reduction=reduction)
    alpha0 = alpha.sum(dim=1)
    cross_entropy = (y * (digamma(alpha0)[:, None] - digamma(alpha))).sum(dim=1)
    entropy = Dirichlet(alpha).entropy()
    per = cross_entropy - entropy_weight * entropy
    return per.mean() if reduction == "mean" else per.sum()


def train_epoch_batchensemble_soft(model, inputs, targets, optimizer, grad_clip_norm=None, amp_enabled=False,
                                   scaler=None, supervised_loss=None, **kwargs):
    if not _soft(targets):
        return _ORIG_BE_EPOCH(model, inputs, targets, optimizer, grad_clip_norm=grad_clip_norm,
                              amp_enabled=amp_enabled, scaler=scaler, supervised_loss=supervised_loss, **kwargs)
    num_members = int(model.num_members)
    criterion = BTF._get_supervised_criterion(supervised_loss)  # noqa: SLF001
    optimizer.zero_grad()
    outputs = model(BTF.tile_be_inputs(inputs, num_members))
    loss = criterion(outputs, targets.repeat(num_members, 1))
    loss.backward()
    if grad_clip_norm is not None:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    optimizer.step()
    return loss.item()


def install(train_targets: np.ndarray, loaders) -> dict:
    soft_counts = [float(c) for c in train_targets.sum(axis=0)]
    BM.get_base_model = _get_base_model
    BT.OPTIMIZERS.setdefault("adamw", torch.optim.AdamW)
    BT._maybe_compile_forward = lambda _m, _d: None  # noqa: SLF001
    BT._rebuild_subensemble_loaders = lambda _c, _i: loaders  # noqa: SLF001
    BTF.postnet_loss = postnet_loss_soft
    BT.train_epoch_batchensemble = train_epoch_batchensemble_soft
    BB._class_counts = lambda _loader, _k: soft_counts  # noqa: SLF001
    return {"postnet_soft_class_counts_min": min(soft_counts), "postnet_soft_class_counts_zero": sum(c == 0 for c in soft_counts)}


# ---------------------------------------------------------------------------------------------- data
def load_feat(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray | None]:
    blob = np.load(path, allow_pickle=True)
    x = np.asarray(blob["features"], np.float32)
    y = np.asarray(blob["targets"], np.float32) if "targets" in blob.files else None
    return x, y


def train_loader(x: np.ndarray, y: np.ndarray, seed: int) -> torch.utils.data.DataLoader:
    ds = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(seed))


def make_cfg(label: str, seed: int, epochs: int) -> OmegaConf:
    bench, _, _, _, over = METHODS[label]
    if bench == "swag":
        method = {"name": "base", "label": "SWAG", "params": {}}
    else:
        method = OmegaConf.to_container(OmegaConf.load(VENDOR / "src/probly_benchmark/configs/method" / f"{bench}.yaml"))
        method.setdefault("params", {}).update(over)
    cfg = {
        "dataset": "appa_real", "base_model": "appa_mlp", "model_type": "logit_classifier", "pretrained": False,
        "epochs": int(epochs), "batch_size": 128, "num_workers": 0, "pin_memory": False, "persistent_workers": False,
        "val_split": 0.0, "cal_split": 0.0, "seed": int(seed), "save_to_disk": False, "amp": False,
        "grad_clip_norm": 1.0, "optimizer": {"name": "adamw", "params": {"lr": 1e-3, "weight_decay": 1e-4}},
        "scheduler": {"name": "cosine"}, "early_stopping": {"patience": 0},
        "supervised_loss": {"name": "cross_entropy", "params": {}}, "method": method,
        "wandb": {"enabled": False},
    }
    if bench == "bayesian":
        cfg["optimizer"]["params"]["weight_decay"] = 0.0
    return OmegaConf.create(cfg)


# ---------------------------------------------------------------------------------------------- training
def fit(label: str, seed: int, xtr, ytr, epochs: int, swag_epochs: int, swag_lr: float):
    bench, _, _, base_p, over = METHODS[label]
    _BASE_P["p"] = base_p
    cfg = make_cfg(label, seed, epochs)
    torch.manual_seed(dseed("appa-bench-fit", label, seed))
    loader = train_loader(xtr, ytr, dseed("appa-bench-shuffle", label, seed))
    loaders = (loader, None)
    info = install(ytr, loaders)
    ctx = BuildContext(base_model_name="appa_mlp", model_type="logit_classifier", num_classes=K, pretrained=False,
                       train_loader=loader, in_features=D)
    model = build_model(cfg.method.name, BT._build_method_kwargs(cfg), ctx)  # noqa: SLF001
    train_kwargs = BT._build_train_kwargs(cfg)  # noqa: SLF001
    train_kwargs.update({"num_classes": K, "base_model_name": "appa_mlp", "in_features": D})
    run = wandb.init(mode="disabled", project="appa_bench")
    t0 = time.time()
    BT.train_model(model, loader, None, cfg, DEVICE, run, train_kwargs)
    info["train_wall_s"] = time.time() - t0
    if bench == "swag":
        t1 = time.time()
        with torch.no_grad():
            model.eval()
            ce = [float(nn.functional.cross_entropy(model(xb), yb, reduction="sum")) for xb, yb in loader]
        info["base_train_ce_eval"] = sum(ce) / len(xtr)
        print(f"  [swag] base head train CE (eval mode) {info['base_train_ce_eval']:.4f}", flush=True)
        sw = swag(model, max_rank=int(over["max_rank"]), scale=float(over["scale"]))
        opt = torch.optim.SGD(sw.parameters(), lr=swag_lr, momentum=0.9, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()
        losses = []
        for ep in range(swag_epochs):
            sw.train()
            tot, nb = 0.0, 0
            for xb, yb in loader:
                opt.zero_grad()
                loss = crit(sw(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(sw.parameters(), 1.0)
                opt.step()
                tot, nb = tot + float(loss.item()), nb + 1
            collect_swag(sw)
            losses.append(tot / nb)
            print(f"  [swag] epoch {ep + 1}/{swag_epochs} lr {swag_lr} loss {tot / nb:.4f} collected {int(sw.num_collected)}",
                  flush=True)
        info.update({"swag_epochs": swag_epochs, "swag_lr": swag_lr, "swag_losses": losses,
                     "swag_collected": int(sw.num_collected), "swag_wall_s": time.time() - t1})
        model = sw
    run.finish()
    model.eval()
    return model, cfg, info


# ---------------------------------------------------------------------------------------------- prediction
def _array(out):
    """The (B, K[, S]) array and its sample axis from a representer output."""
    t = out
    for attr in ("tensor",):
        if hasattr(t, attr) and not torch.is_tensor(t):
            t = getattr(t, attr)
    for attr, fn in (("logits", None), ("log_probabilities", None), ("probabilities", "log")):
        if hasattr(t, attr) and not torch.is_tensor(t):
            arr = getattr(t, attr)
            return (torch.log(arr.clamp_min(LOG_EPS)) if fn == "log" else arr), out
    if torch.is_tensor(t):
        return t, out
    raise TypeError(f"cannot extract an array from {type(out)}")


def to_nks(out, batch: int) -> np.ndarray:
    arr, _ = _array(out)
    arr = arr.detach().float()
    if arr.ndim == 2:
        arr = arr.unsqueeze(2)
    elif arr.ndim == 3:
        # find the class axis (size K) and the batch axis (size B); the remaining one is the sample axis
        dims = list(arr.shape)
        b_ax = dims.index(batch)
        k_ax = [i for i, d in enumerate(dims) if d == K and i != b_ax][0]
        s_ax = ({0, 1, 2} - {b_ax, k_ax}).pop()
        arr = arr.permute(b_ax, k_ax, s_ax)
    else:
        raise RuntimeError(f"unexpected output shape {tuple(arr.shape)}")
    if arr.shape[0] != batch or arr.shape[1] != K:
        raise RuntimeError(f"shape {tuple(arr.shape)} vs B={batch}, K={K}")
    return arr.cpu().numpy().astype(np.float32)


def to_alpha(out) -> np.ndarray:
    for obj in (out, getattr(out, "tensor", None)):
        if obj is not None and hasattr(obj, "alphas"):
            return obj.alphas.detach().float().cpu().numpy()
    if torch.is_tensor(out):
        return out.detach().float().cpu().numpy()
    raise TypeError(f"no alphas in {type(out)}")


@torch.no_grad()
def predict(label: str, model, x: np.ndarray, seed: int, tag: str) -> dict:
    _, schema, S, _, _ = METHODS[label]
    torch.manual_seed(dseed("appa-bench-predict", label, seed, tag))
    rep = representer(model, num_samples=S) if S is not None else representer(model)
    chunks = []
    for start in range(0, len(x), 256):
        xb = torch.from_numpy(x[start:start + 256])
        out = rep.predict(xb)
        chunks.append(to_nks(out, len(xb)) if schema == "logits_nks" else to_alpha(out))
    arr = np.concatenate(chunks, axis=0)
    idx = np.arange(len(x), dtype=np.int64)
    if schema == "logits_nks":
        return {"logits": arr, "indices": idx}
    alpha = arr.astype(np.float32)
    return {"alpha": alpha, "evidence": (alpha.sum(axis=1) - alpha.shape[1]).astype(np.float32), "indices": idx}


def _plain(x) -> dict:
    return OmegaConf.to_container(x) if OmegaConf.is_config(x) else dict(x or {})


def write_run(d: pathlib.Path, pred: dict, cfg_yaml: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg_yaml, sort_keys=True))
    np.savez_compressed(d / "predictions.npz", **pred)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, choices=sorted(METHODS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="20261020")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--swag-epochs", type=int, default=40)
    ap.add_argument("--swag-lr", type=float, default=0.05)
    ap.add_argument("--suffix", default="", help="run-dir suffix for checks (e.g. __lr0p05)")
    ap.add_argument("--smoke", action="store_true", help="2 epochs (2 SWAG epochs); run dir suffix __smoke")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    epochs, swag_epochs = (2, 2) if a.smoke else (a.epochs, a.swag_epochs)
    run_name = f"{a.tag}_main_{a.label}_appa_real_seed{a.seed}" + ("__smoke" if a.smoke else "") + a.suffix
    run_dir = A / "runs" / run_name
    if (run_dir / "predictions.npz").exists():
        raise SystemExit(f"{run_dir} already has predictions; refusing to overwrite")
    xtr, ytr = load_feat(A / "feat" / "train.npz")
    xte, _ = load_feat(A / "feat" / "test.npz")
    if ytr is None or ytr.shape != (len(xtr), K) or not np.allclose(ytr.sum(1), 1.0, atol=1e-4):
        raise SystemExit("train targets are not row-stochastic (N, 101) vote distributions")
    t0 = time.time()
    model, cfg, info = fit(a.label, a.seed, xtr, ytr, epochs, swag_epochs, a.swag_lr)
    t1 = time.time()
    pred = predict(a.label, model, xte, a.seed, "test")
    again = predict(a.label, model, xte, a.seed, "test")
    key = "logits" if "logits" in pred else "alpha"
    gate = float(np.max(np.abs(pred[key] - again[key])))
    if gate != 0.0:
        raise SystemExit(f"repeat prediction of the test set differs (max |diff| {gate:.3g})")
    bench, schema, S, base_p, over = METHODS[a.label]
    S_eff = int(pred["logits"].shape[2]) if schema == "logits_nks" else None
    commit = subprocess.run(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    method_block = {"name": a.label, "upstream_method": bench, "output_schema": schema, "n_samples": S_eff,
                    "base_dropout_p": base_p, "params": _plain(cfg.method.get("params")), "train": _plain(cfg.method.get("train")),
                    "probly_upstream_commit": commit}
    if bench == "swag":
        method_block["params"] = dict(over)
        method_block["train"] = {"swag_epochs": swag_epochs, "swag_lr": a.swag_lr, "momentum": 0.9, "weight_decay": 1e-4,
                                 "collect": "once per epoch"}
    recipe = {k: OmegaConf.to_container(cfg[k]) if OmegaConf.is_config(cfg[k]) else cfg[k]
              for k in ("epochs", "batch_size", "optimizer", "scheduler", "grad_clip_norm", "amp", "early_stopping")}
    cfg_yaml = {"method": method_block, "dataset": yaml.safe_load(CFG.read_text()), "seed": a.seed,
                "appa_bench": {"recipe": recipe, "train_labels": "vote distribution", "validation": "none"}}
    write_run(run_dir, pred, cfg_yaml)
    torch.save(model.state_dict(), run_dir / "model.pt")
    for s in OOD_SETS:
        xo, _ = load_feat(A / "feat_ood" / s / "test.npz")
        write_run(A / f"ood_pred_{a.tag}" / run_name / s, predict(a.label, model, xo, a.seed, s), cfg_yaml)
    meta = {"run": run_name, "label": a.label, "seed": a.seed, "upstream_commit": commit, "smoke": a.smoke,
            "n_train": int(len(xtr)), "n_test": int(len(xte)), "S": S_eff, "schema": schema,
            "gate_repeat_predict_max_abs_diff": gate, "fit_wall_s": t1 - t0, "predict_wall_s": time.time() - t1,
            "torch": torch.__version__, "threads": torch.get_num_threads(), **info}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[appa_bench] {run_name}: schema {schema} S {S_eff} fit {t1 - t0:.0f}s predict {time.time() - t1:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
