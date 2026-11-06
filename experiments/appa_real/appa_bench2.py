"""APPA-REAL: all fifteen methods on upstream probly with one early-stopped recipe (run tag 20261021).

Upstream probly at $EUEVAL_PROBLY_UPSTREAM (commit 9b35ae48, unmodified); the base networks, the soft-target adapters
and data loading come from appa_bench.py.

Recipe, identical for every method: cached ResNet-101 features (appa/feat/{train,valid,test}.npz; valid = APPA-REAL's
official validation split, 1,500 images), targets the annotator distribution over the ages 0..100 for training and
validation; head Linear(2048, 128) -> ReLU -> Dropout(p) -> Linear(128, 101) with p = 0.1 (0 for Laplace and under the
MC-Dropout and DropConnect transforms, which insert their own dropout); AdamW lr 1e-3, wd 1e-4 (MFVI wd 0), batch 128,
gradient clipping 1.0, cosine schedule over at most 400 epochs; early stopping with patience 30 on the validation
log-loss of the method's predictive distribution against the annotator distribution, best checkpoint restored
(upstream _training_loop: EarlyStopping + BestModelTracker). The validation predictive is the test-time one: the mean
over the evaluation samples for sampling methods (20; seeded, the same seed at every epoch, the training RNG state
restored afterwards), the ensemble mean for BatchEnsemble, the Dirichlet mean for Evidential, PostNet and NatPN, the
softmax head for DDU. Upstream trains Deep-Ensemble members, SubEnsemble heads and SubEnsemble's encoder warm-up one
after another, so each early-stops on its own validation log-loss.

Method settings: MC-Dropout p = 0.1 (upstream ``dropout`` with p 0.1, which prepends Dropout to every Linear but the
first, i.e. the head's dropout is kept at test time; 20 samples); Deep Ensembles (upstream ``ensemble``, 5 members);
Evidential (upstream ``evidential_classification``; loss and KL variants in TRAIN_OVER); DDU (upstream ``ddu``,
sn_coeff 3; the class-conditional GMM is fitted after training on the training features with the argmax of the
annotator distribution); last-layer Laplace (laplace-torch, KFAC, GLM, fitted post hoc on the early-stopped base with
argmax labels; prior precision by upstream's grid search over 100 values in [1e-4, 1e4] with the GLM probit predictive
on the validation split, scored by the log-loss against the annotator distribution; 20 GLM samples at test).

SWAG: the early-stopped base (upstream ``base``), then 40 epochs of SGD at a constant lr (momentum 0.9, wd 1e-4), one
collect_swag per epoch, max_rank 20, scale 0.5, for each lr in {0.002, 0.01, 0.05} from the same base; the lr with the
lowest validation log-loss of the 30-sample SWAG predictive is kept; the validation log-loss of the base and of every
lr is recorded.

Soft-target adapters added to those of appa_bench.py: the Evidential MSE loss and its KL term (one-hot -> annotator
distribution; alpha_tilde = q + (1 - q) alpha), and DDU's density fit (argmax labels).

Outputs as appa_bench.py (fork schema; DDU writes ddu_probs_density), plus val_predictions.npz and meta.json: per model
the epochs run and the best epoch, the validation log-loss curve, wall times.

    PYTHONPATH=$EUEVAL_PROBLY_UPSTREAM/src $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python bridge/appa_bench2.py --label laplace --seed 0
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import pathlib
import subprocess
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import appa_bench as AB  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import wandb  # noqa: E402
import yaml  # noqa: E402
from laplace import Laplace  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch import nn  # noqa: E402

from probly.layers.torch import SNCoeffParametrization  # noqa: E402
from probly.method.swag import collect_swag, swag  # noqa: E402
from probly.representer import representer  # noqa: E402
from probly_benchmark import train as BT  # noqa: E402
from probly_benchmark import train_funcs as BTF  # noqa: E402
from probly_benchmark.builders import BuildContext, build_model  # noqa: E402

K, D = AB.K, AB.D
MAX_EPOCHS, PATIENCE = 400, 30
SWAG_LRS = (0.002, 0.01, 0.05)
LAPLACE_GRID = 100   # upstream default (laplace-torch gridsearch, log10 prior precision in [-4, 4])
# label -> (upstream method, fork schema, evaluation samples (None: members / one distribution), base dropout p, params)
METHODS: dict[str, tuple[str, str, int | None, float, dict]] = {
    "mc_dropout": ("dropout", "logits_nks", 20, 0.0, {"p": 0.1}),
    "mc_dropout_p05": ("dropout", "logits_nks", 20, 0.0, {"p": 0.5}),
    "dropconnect_p05": ("dropconnect", "logits_nks", 20, 0.0, {"p": 0.5}),
    "ensemble": ("ensemble", "logits_nks", None, 0.1, {"num_members": 5, "reset_params": True}),
    "evidential": ("evidential_classification", "evidential_alpha", None, 0.1, {}),
    "evidential_ce": ("evidential_classification", "evidential_alpha", None, 0.1, {}),
    "evidential_kl0": ("evidential_classification", "evidential_alpha", None, 0.1, {}),
    "evidential_ce_kl0": ("evidential_classification", "evidential_alpha", None, 0.1, {}),
    "evidential_kl10k": ("evidential_classification", "evidential_alpha", None, 0.1, {}),
    "evidential_kl001": ("evidential_classification", "evidential_alpha", None, 0.1, {}),
    "ddu": ("ddu", "ddu_probs_density", None, 0.1, {"sn_coeff": 3.0}),
    "laplace": ("laplace", "logits_nks", 20, 0.0, {}),
    "bayesian": ("bayesian", "logits_nks", 20, 0.1, {"use_base_weights": False}),
    "batchensemble": ("batchensemble", "logits_nks", None, 0.1, {}),
    "subensemble": ("subensemble", "logits_nks", None, 0.1, {}),
    "sngp": ("sngp", "logits_nks", 20, 0.1, {}),
    "het_net": ("het_net", "logits_nks", None, 0.1, {}),
    "postnet": ("posterior_network", "evidential_alpha", None, 0.1, {}),
    "natpn": ("natural_posterior_network", "evidential_alpha", None, 0.1, {}),
    "swag": ("base", "logits_nks", 30, 0.1, {"max_rank": 20, "scale": 0.5}),
}
# Upstream train-block overrides of the Evidential variants. evidential_ce: upstream's Dirichlet expected cross-entropy
# loss instead of the MSE loss, KL term as configured upstream. evidential_kl0 / evidential_ce_kl0: the MSE or the
# cross-entropy loss without the KL regularizer; with the upstream KL weight the predictions collapse to the uniform
# Dirichlet mean at K = 101. The paper's Evidential network is evidential_ce_kl0. evidential_kl10k / evidential_kl001:
# upstream's many-class setting (configs/override/evidential_classification_resnet50_imagenet.yaml: KL weight about
# 10/K, annealing over 25% of the epoch budget): MSE loss, kl_weight 10/K = 0.099 (or 0.01), annealing over 100 of the
# 400 epochs, and the support-based soft KL (SUPPORT_KL below).
TRAIN_OVER: dict[str, dict] = {"evidential_ce": {"loss": "ce"}, "evidential_kl0": {"kl_weight": 0.0},
                               "evidential_ce_kl0": {"loss": "ce", "kl_weight": 0.0},
                               "evidential_kl10k": {"kl_weight": 10.0 / 101, "annealing_epochs": 100},
                               "evidential_kl001": {"kl_weight": 0.01, "annealing_epochs": 100}}
SUPPORT_KL = {"evidential_kl10k", "evidential_kl001"}
STATE: dict = {"top": None, "label": None, "seed": 0, "xva": None, "yva": None, "hist": {}, "order": []}


# ---------------------------------------------------------------------------------------------- soft-target adapters
def evidential_ce_soft(alphas, targets):
    if not AB._soft(targets):  # noqa: SLF001
        return _ORIG_EV_CE(alphas, targets)
    return (torch.digamma(alphas.sum(1)) - (targets * torch.digamma(alphas)).sum(1)).mean()


_ORIG_EV_CE = BTF.EVIDENTIAL_LOSSES["ce"]


def evidential_mse_soft(alphas, targets):
    y = targets if AB._soft(targets) else F.one_hot(targets, alphas.size(1)).float()  # noqa: SLF001
    s = alphas.sum(1, keepdim=True)
    p = alphas / s
    return (((y - p) ** 2) + p * (1 - p) / (s + 1)).sum(1).mean()


_ORIG_EV_KL = BTF.evidential_kl_divergence


def evidential_kl_soft(alphas, targets):
    """Soft 'misleading evidence' removal. Default: alpha_tilde = q + (1 - q) alpha. Support-based (SUPPORT_KL
    labels): alpha_tilde_c = 1 + (alpha_c - 1) 1[q_c = 0], i.e. evidence on ages without a vote is penalized and
    evidence on voted ages is not. Both equal Sensoy's y + (1 - y) alpha for one-hot q."""
    if not AB._soft(targets):  # noqa: SLF001
        return _ORIG_EV_KL(alphas, targets)
    if STATE.get("label") in SUPPORT_KL:
        return _ORIG_EV_KL_FROM_TILDE(1 + (alphas - 1) * (targets == 0).to(alphas.dtype))
    return _ORIG_EV_KL_FROM_TILDE(targets + (1 - targets) * alphas)


def _ORIG_EV_KL_FROM_TILDE(alphas_tilde):  # noqa: N802
    """KL(Dir(alpha_tilde) || Dir(1)) per sample, averaged (the upstream term after its one-hot masking)."""
    k = alphas_tilde.size(1)
    s = alphas_tilde.sum(1)
    first = torch.lgamma(s) - torch.lgamma(torch.tensor(float(k))) - torch.lgamma(alphas_tilde).sum(1)
    second = ((alphas_tilde - 1) * (torch.digamma(alphas_tilde) - torch.digamma(s)[:, None])).sum(1)
    return (first + second).mean()


_ORIG_DDU_FIT = BT._fit_ddu_density_head  # noqa: SLF001


def ddu_fit_argmax(model, train_loader, device, amp_enabled=False):
    xs, ys = zip(*[(x, y.argmax(1) if AB._soft(y) else y) for x, y in train_loader])  # noqa: SLF001
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.cat(xs), torch.cat(ys)), batch_size=256)
    return _ORIG_DDU_FIT(model, loader, device, amp_enabled)


# ---------------------------------------------------------------------------------------------- predictive
def outputs(label: str, model, x: np.ndarray, seed: int, tag: str) -> dict:
    """The fork-schema arrays of the method's predictive on x (seeded)."""
    _, schema, S, _, _ = METHODS[label]
    torch.manual_seed(AB.dseed("appa-bench2-predict", label, seed, tag))
    (model if hasattr(model, "eval") else model.model).eval()   # laplace-torch objects have no eval()
    idx = np.arange(len(x), dtype=np.int64)
    chunks = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            xb = torch.from_numpy(x[start:start + 256])
            if label == "laplace":
                ps = model.predictive_samples(xb, pred_type="glm", n_samples=S)   # (S, B, K) probabilities
                chunks.append(torch.log(ps.clamp_min(AB.LOG_EPS)).permute(1, 2, 0).float().numpy())
            elif schema == "evidential_alpha":
                chunks.append(model(xb).float().numpy())
            elif schema == "ddu_probs_density":
                f = model.encoder(xb)
                chunks.append((torch.softmax(model.classification_head(f), 1).float().numpy(),
                               torch.logsumexp(model.density_head(f), 1).float().numpy()))
            else:
                rep = representer(model, num_samples=S) if S is not None else representer(model)
                chunks.append(AB.to_nks(rep.predict(xb), len(xb)))
    if schema == "ddu_probs_density":
        return {"probs": np.concatenate([c[0] for c in chunks]), "density": np.concatenate([c[1] for c in chunks]),
                "indices": idx}
    arr = np.concatenate(chunks, axis=0)
    if schema == "evidential_alpha":
        return {"alpha": arr, "evidence": (arr.sum(1) - K).astype(np.float32), "indices": idx}
    return {"logits": arr, "indices": idx}


def mean_probs(out: dict) -> np.ndarray:
    if "logits" in out:
        lg = out["logits"].astype(np.float64)
        p = np.exp(lg - lg.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True)).mean(2)
    if "alpha" in out:
        a = out["alpha"].astype(np.float64)
        return a / a.sum(1, keepdims=True)
    return out["probs"].astype(np.float64) / out["probs"].sum(1, keepdims=True)


def nll(q: np.ndarray, y: np.ndarray) -> float:
    return float(-(y * np.log(np.clip(q, 1e-12, None))).sum(1).mean())


def val_fn(model, val_loader, device, amp_enabled=False, epoch=0, **kwargs):  # noqa: ARG001
    """Validation log-loss against the vote distribution: the method's predictive for the top model, the member's
    own softmax for ensemble members, SubEnsemble heads / warm-up and the Laplace / SWAG base."""
    rng = torch.get_rng_state()
    try:
        if model is STATE["top"] and STATE["label"] not in ("laplace", "swag"):
            loss = nll(mean_probs(outputs(STATE["label"], model, STATE["xva"], STATE["seed"], "val")), STATE["yva"])
        else:
            model.eval()
            with torch.no_grad():
                logits = torch.cat([model(torch.from_numpy(STATE["xva"][i:i + 512])) for i in range(0, len(STATE["xva"]), 512)])
            loss = nll(torch.softmax(logits.double(), 1).numpy(), STATE["yva"])
    finally:
        torch.set_rng_state(rng)
    if id(model) not in STATE["hist"]:
        STATE["hist"][id(model)] = []
        STATE["order"].append(id(model))
    STATE["hist"][id(model)].append(loss)
    return {"loss": loss}


_ORIG_SN_FORWARD = SNCoeffParametrization.forward


def sn_forward_eval_frozen(self, weight):
    """DDU's spectral-norm parametrization without the power-iteration buffer update in eval mode.

    Upstream (9b35ae48) updates ``_u`` at every forward pass, also in eval mode, so DDU's predictions depend on how
    many forward passes ran before (two identical test passes differed by up to 8.8e-4 in probability). Training mode
    is unchanged; in eval mode the same one-step estimate is computed from the stored ``_u`` without storing it back,
    as torch's own spectral_norm does."""
    if self.training:
        return _ORIG_SN_FORWARD(self, weight)
    w_mat = weight.reshape(weight.shape[0], -1)
    with torch.no_grad():
        v = F.normalize(w_mat.T @ self._u, dim=0)
        u = F.normalize(w_mat @ v, dim=0)
    sigma = u @ (w_mat @ v)
    return weight * (self.coeff / sigma.clamp(min=self.coeff))


def install2(ytr, loaders) -> dict:
    info = AB.install(ytr, loaders)
    BT.validate = val_fn
    BT.validate_cross_entropy = val_fn
    BT.validate_batchensemble = val_fn
    BTF.EVIDENTIAL_LOSSES["mse"] = evidential_mse_soft
    BTF.EVIDENTIAL_LOSSES["ce"] = evidential_ce_soft
    BTF.evidential_kl_divergence = evidential_kl_soft
    BT._fit_ddu_density_head = ddu_fit_argmax  # noqa: SLF001
    SNCoeffParametrization.forward = sn_forward_eval_frozen
    return info


def make_cfg2(label: str, seed: int):
    bench, _, _, _, over = METHODS[label]
    if bench in ("base", "laplace"):
        method = {"name": "base", "label": label, "params": {}}
    else:
        method = OmegaConf.to_container(OmegaConf.load(AB.VENDOR / "src/probly_benchmark/configs/method" / f"{bench}.yaml"))
        method.setdefault("params", {}).update(over)
        if label in TRAIN_OVER:
            method.setdefault("train", {}).update(TRAIN_OVER[label])
    cfg = {
        "dataset": "appa_real", "base_model": "appa_mlp", "model_type": "logit_classifier", "pretrained": False,
        "epochs": MAX_EPOCHS, "batch_size": 128, "num_workers": 0, "pin_memory": False, "persistent_workers": False,
        "val_split": 0.0, "cal_split": 0.0, "seed": int(seed), "save_to_disk": False, "amp": False,
        "grad_clip_norm": 1.0, "optimizer": {"name": "adamw", "params": {"lr": 1e-3, "weight_decay": 1e-4}},
        "scheduler": {"name": "cosine"}, "early_stopping": {"patience": PATIENCE, "min_delta": 0.0},
        "supervised_loss": {"name": "cross_entropy", "params": {}}, "method": method, "wandb": {"enabled": False},
    }
    if bench == "bayesian":
        cfg["optimizer"]["params"]["weight_decay"] = 0.0
    return OmegaConf.create(cfg)


def stop_summary() -> list[dict]:
    out = []
    for i, k in enumerate(STATE["order"]):
        h = STATE["hist"][k]
        out.append({"model": i, "epochs_run": len(h), "best_epoch": int(np.argmin(h)) + 1, "best_val_nll": float(min(h)),
                    "val_nll_curve": [round(v, 5) for v in h]})
    return out


# ---------------------------------------------------------------------------------------------- training
def fit(label: str, seed: int, xtr, ytr, xva, yva) -> tuple:
    bench, schema, S, base_p, over = METHODS[label]
    AB._BASE_P["p"] = base_p  # noqa: SLF001
    cfg = make_cfg2(label, seed)
    torch.manual_seed(AB.dseed("appa-bench2-fit", label, seed))
    loader = AB.train_loader(xtr, ytr, AB.dseed("appa-bench2-shuffle", label, seed))
    val_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(xva), torch.from_numpy(yva)),
                                             batch_size=512)
    info = install2(ytr, (loader, val_loader))
    STATE.update({"label": label, "seed": seed, "xva": xva, "yva": yva.astype(np.float64), "hist": {}, "order": []})
    train_kwargs = BT._build_train_kwargs(cfg)  # noqa: SLF001
    train_kwargs.update({"num_classes": K, "base_model_name": "appa_mlp", "in_features": D})
    run = wandb.init(mode="disabled", project="appa_bench2")
    t0 = time.time()
    if label == "laplace":
        base = AB._get_base_model("appa_mlp", K)  # noqa: SLF001
        STATE["top"] = base
        BT._training_loop(base, loader, val_loader, cfg, AB.DEVICE, run, train_kwargs,  # noqa: SLF001
                          train_fn=BTF.train_epoch_cross_entropy, val_fn=val_fn)
        base.eval()
        info["base_val_nll"] = STATE["hist"][id(base)][int(np.argmin(STATE["hist"][id(base)]))]
        params = dict(OmegaConf.to_container(OmegaConf.load(AB.VENDOR / "src/probly_benchmark/configs/method/laplace.yaml"))["params"])
        model = Laplace(base, **params)
        fit_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(xtr),
                                                 torch.from_numpy(ytr.argmax(1))), batch_size=128)
        model.fit(fit_loader)
        grid = np.logspace(-4, 4, LAPLACE_GRID)
        tg = time.time()
        scores = []
        for pp in grid:   # chunks of 256: the last-layer Jacobians of 1,500 rows at once need about 8 GB
            model.prior_precision = float(pp)
            with torch.no_grad():
                q = np.concatenate([model(torch.from_numpy(xva[i:i + 256]), pred_type="glm", link_approx="probit")
                                    .double().numpy() for i in range(0, len(xva), 256)])
            scores.append(nll(q, yva.astype(np.float64)))
        best = int(np.argmin(scores))
        model.prior_precision = float(grid[best])
        info["laplace_grid_wall_s"] = time.time() - tg
        info.update({"laplace_grid_size": LAPLACE_GRID, "laplace_grid_val_nll": [round(v, 5) for v in scores],
                     "laplace_params": params, "laplace_prior_precision": float(grid[best]),
                     "laplace_grid_val_nll_best": scores[best], "laplace_grid_edge": best in (0, len(grid) - 1),
                     "laplace_fit_labels": "argmax of the vote distribution"})
    elif label == "swag":
        ctx = BuildContext(base_model_name="appa_mlp", model_type="logit_classifier", num_classes=K, pretrained=False,
                           train_loader=loader, in_features=D)
        base = build_model("base", {}, ctx)
        STATE["top"] = base
        BT.train_model(base, loader, val_loader, cfg, AB.DEVICE, run, train_kwargs)
        base.eval()
        h = STATE["hist"][id(base)]
        info["base_val_nll"] = float(min(h))
        base_state = copy.deepcopy(base.state_dict())
        crit = nn.CrossEntropyLoss()
        cands = {}
        for lr in SWAG_LRS:
            base.load_state_dict(base_state)
            sw = swag(base, max_rank=int(over["max_rank"]), scale=float(over["scale"]))
            opt = torch.optim.SGD(sw.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
            torch.manual_seed(AB.dseed("appa-bench2-swag", seed, lr))
            losses = []
            for _ in range(40):
                sw.train()
                tot = nb = 0
                for xb, yb in loader:
                    opt.zero_grad()
                    loss = crit(sw(xb), yb)
                    loss.backward()
                    nn.utils.clip_grad_norm_(sw.parameters(), 1.0)
                    opt.step()
                    tot, nb = tot + float(loss.item()), nb + 1
                collect_swag(sw)
                losses.append(round(tot / nb, 5))
            v = nll(mean_probs(outputs("swag", sw, xva, seed, "val")), yva.astype(np.float64))
            cands[lr] = (v, sw, losses)
            print(f"  [swag] lr {lr}: val NLL {v:.5f} (base {info['base_val_nll']:.5f}); train CE {losses[0]} -> {losses[-1]}",
                  flush=True)
        lr_best = min(cands, key=lambda k: cands[k][0])
        model = cands[lr_best][1]
        info.update({"swag_lr": lr_best, "swag_val_nll": {str(k): v[0] for k, v in cands.items()},
                     "swag_train_ce": {str(k): v[2] for k, v in cands.items()}})
    else:
        ctx = BuildContext(base_model_name="appa_mlp", model_type="logit_classifier", num_classes=K, pretrained=False,
                           train_loader=loader, in_features=D)
        model = build_model(cfg.method.name, BT._build_method_kwargs(cfg), ctx)  # noqa: SLF001
        STATE["top"] = model
        BT.train_model(model, loader, val_loader, cfg, AB.DEVICE, run, train_kwargs)
    info["train_wall_s"] = time.time() - t0
    info["stopping"] = stop_summary()
    run.finish()
    (model if hasattr(model, "eval") else model.model).eval()
    return model, cfg, info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, choices=sorted(METHODS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="20261021")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="smoke tests only")
    ap.add_argument("--laplace-grid", type=int, default=LAPLACE_GRID, help="smoke tests only")
    a = ap.parse_args()
    globals()["MAX_EPOCHS"] = a.max_epochs
    globals()["LAPLACE_GRID"] = a.laplace_grid
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    run_name = f"{a.tag}_main_{a.label}_appa_real_seed{a.seed}{a.suffix}"
    run_dir = AB.A / "runs" / run_name
    if (run_dir / "predictions.npz").exists():
        raise SystemExit(f"{run_dir} already has predictions; refusing to overwrite")
    xtr, ytr = AB.load_feat(AB.A / "feat" / "train.npz")
    xva, yva = AB.load_feat(AB.A / "feat" / "valid.npz")
    xte, yte = AB.load_feat(AB.A / "feat" / "test.npz")
    for name, y in (("train", ytr), ("valid", yva)):
        if y is None or y.shape[1] != K or not np.allclose(y.sum(1), 1.0, atol=1e-4):
            raise SystemExit(f"{name} targets are not row-stochastic (N, 101) vote distributions")
    t0 = time.time()
    model, cfg, info = fit(a.label, a.seed, xtr, ytr, xva, yva)
    t1 = time.time()
    pred = outputs(a.label, model, xte, a.seed, "test")
    again = outputs(a.label, model, xte, a.seed, "test")
    key = [k for k in pred if k != "indices"][0]
    gate = float(np.max(np.abs(pred[key] - again[key])))
    if gate != 0.0:
        raise SystemExit(f"repeat prediction of the test set differs (max |diff| {gate:.3g})")
    val_out = outputs(a.label, model, xva, a.seed, "val")
    bench, schema, S, base_p, over = METHODS[a.label]
    S_eff = int(pred["logits"].shape[2]) if schema == "logits_nks" else None
    commit = subprocess.run(["git", "-C", str(AB.VENDOR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    method_block = {"name": a.label, "upstream_method": bench, "output_schema": schema, "n_samples": S_eff,
                    "base_dropout_p": base_p, "params": AB._plain(cfg.method.get("params")) or dict(over),  # noqa: SLF001
                    "train": AB._plain(cfg.method.get("train")), "probly_upstream_commit": commit}  # noqa: SLF001
    recipe = {k: OmegaConf.to_container(cfg[k]) if OmegaConf.is_config(cfg[k]) else cfg[k]
              for k in ("epochs", "batch_size", "optimizer", "scheduler", "grad_clip_norm", "amp", "early_stopping")}
    cfg_yaml = {"method": method_block, "dataset": yaml.safe_load(AB.CFG.read_text()), "seed": a.seed,
                "appa_bench2": {"recipe": recipe, "train_labels": "vote distribution",
                                "validation": "official valid split (1,500), log-loss of the predictive vs votes",
                                "patience": PATIENCE, "max_epochs": MAX_EPOCHS}}
    AB.write_run(run_dir, pred, cfg_yaml)
    torch.save(model.state_dict() if hasattr(model, "state_dict") else {}, run_dir / "model.pt")
    for s in AB.OOD_SETS:
        xo, _ = AB.load_feat(AB.A / "feat_ood" / s / "test.npz")
        AB.write_run(AB.A / f"ood_pred_{a.tag}" / run_name / s, outputs(a.label, model, xo, a.seed, s), cfg_yaml)
    np.savez_compressed(run_dir / "val_predictions.npz", **val_out)
    qv, qt = mean_probs(val_out), mean_probs(pred)
    ages = np.arange(K)
    meta = {"run": run_name, "label": a.label, "seed": a.seed, "upstream_commit": commit, "schema": schema, "S": S_eff,
            "n_train": int(len(xtr)), "n_val": int(len(xva)), "n_test": int(len(xte)),
            "val_nll": nll(qv, yva.astype(np.float64)), "test_nll": nll(qt, yte.astype(np.float64)),
            "val_mae": float(np.abs(qv @ ages - yva @ ages).mean()), "test_mae": float(np.abs(qt @ ages - yte @ ages).mean()),
            "gate_repeat_predict_max_abs_diff": gate, "fit_wall_s": t1 - t0, "predict_wall_s": time.time() - t1,
            "torch": torch.__version__, "threads": torch.get_num_threads(), **info}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    stops = [(s["epochs_run"], s["best_epoch"]) for s in info["stopping"]]
    print(f"[appa_bench2] {run_name}: val NLL {meta['val_nll']:.4f} test NLL {meta['test_nll']:.4f} "
          f"test MAE {meta['test_mae']:.2f} (epochs run, best) {stops} fit {t1 - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
