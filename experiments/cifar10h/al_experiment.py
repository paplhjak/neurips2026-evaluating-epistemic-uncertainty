"""Active learning on CIFAR-10 with the regret evaluated on CIFAR-10H: the own-code arms.

Imports the fork-of-record read-only (data, ResNet-18, the canonical CIFAR loaders, probly's dropout transform); all
outputs go to $EUEVAL_WORKDIR/al/ (or --out-root), and nothing is written into a probly checkout.

Protocol:
- Pool: the CIFAR-10 training split (50k images in the order of the fork's CIFAR10NoMD5), one label per image.
  Deterministic initial labeled set and per-round acquisitions, seeded by blake2b(tag, seed[, round]), so every
  strategy shares the same initial set and candidate pool per seed (1,000 initial labels and 1,000 per round for 9
  rounds: --init-size, --acq-size, --rounds).
- The round-0 model is trained once per seed and shared by all single-model strategies.
- Each round: score the unlabeled pool with the current model, acquire the top `acq_size` points, and retrain a fresh
  ResNet-18 from scratch on the enlarged labeled set (fresh deterministic initialization per (seed, strategy, round)).
- Training recipe, the CIFAR-10 recipe on the labeled subset: RandomCrop(32, 4) + HFlip + normalize, SGD lr 0.1,
  momentum 0.9, wd 5e-4, cosine schedule over `epochs` (200), batch 128, cross-entropy on the hard labels. The same
  fixed epoch count for every strategy and round, final-epoch state.
- Strategies (STRATEGIES): random; margin, entropy, least_confidence; BALD (mutual information under probly's dropout
  transform, p = 0.1, S = 20, the MC-Dropout construction of the fork's mc_dropout method) with its total and
  aleatoric variants dropout_tu and dropout_au; post-hoc last-layer Laplace and DropConnect (eu, tu, au); Deep
  Ensembles with their own member trajectory (eu, tu, au); the fork's Evidential and DDU through al_native.py; and the
  loss-specific arms <family>_<eu|tu|au>_<zo|br>, which score by the 0/1-loss or the Brier decomposition instead of
  the log-loss one.
- Per-round outputs: model checkpoint ({"state_dict": ...}, readable by fit_uncertainty --classifier-state-dict-path),
  acquired indices, CIFAR-10 test accuracy, and curve.json. The regret of every round on CIFAR-10H is computed by the
  pipeline stages of the fork-of-record in the same job (al_traj.sbatch).
"""
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HOME = pathlib.Path.home()
ARCHIVE = eueval_paths.PROBLY_RECORD
REB = eueval_paths.WORKDIR
sys.path.insert(0, str(ARCHIVE))
sys.path.insert(0, str(ARCHIVE / "src"))

from torchvision import transforms as T  # noqa: E402

from experiments.epistemic_eval.datasets.cifar10_canonical import CIFAR10NoMD5  # noqa: E402
from probly.method.dropout import dropout  # noqa: E402
from probly_benchmark.resnet import ResNet18  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CIFAR_ROOT = str(ARCHIVE / "data/cifar10h")
NORM = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.201))

TRAIN_TF = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                      T.ToTensor(), T.Normalize(*NORM)])
EVAL_TF = T.Compose([T.ToTensor(), T.Normalize(*NORM)])


def dseed(*parts) -> int:
    """Deterministic cross-process seed from string parts."""
    b = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(b, "big") % (2**31)


def train_model(labeled_idx: np.ndarray, seed: int, tag: str, epochs: int) -> nn.Module:
    """Train a fresh ResNet-18 from scratch on the labeled subset (the CIFAR-10 recipe)."""
    torch.manual_seed(dseed("al-init", tag, seed))
    model = ResNet18().to(DEVICE)
    train_ds = CIFAR10NoMD5(root=CIFAR_ROOT, train=True, transform=TRAIN_TF)
    subset = torch.utils.data.Subset(train_ds, labeled_idx.tolist())
    gen = torch.Generator().manual_seed(dseed("al-shuffle", tag, seed))
    loader = torch.utils.data.DataLoader(subset, batch_size=128, shuffle=True,
                                         num_workers=8, pin_memory=True, generator=gen)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9,
                          weight_decay=5e-4, nesterov=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    model.train()
    for ep in range(epochs):
        total, nb = 0.0, 0
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        sched.step()
        if ep % max(1, epochs // 5) == 0 or ep == epochs - 1:
            print(f"    [{tag}] epoch {ep + 1}/{epochs} loss {total / max(nb, 1):.4f}", flush=True)
    return model.eval()


@torch.no_grad()
def forward_probs(model: nn.Module, idx: np.ndarray, mc_samples: int = 0,
                  batch: int = 1000, mc_seed_key: tuple = (),
                  train_split: bool = True) -> np.ndarray:
    """Softmax probs on train-set rows `idx` (eval transform, canonical order).

    mc_samples == 0: deterministic single pass -> (n, 10).
    mc_samples > 0: probly dropout(p=0.1) transform, dropout-only train mode, S stochastic passes -> (n, 10, S), the
    construction of the fork's mc_dropout method.
    """
    ds = CIFAR10NoMD5(root=CIFAR_ROOT, train=train_split, transform=EVAL_TF)
    subset = torch.utils.data.Subset(ds, idx.tolist())
    loader = torch.utils.data.DataLoader(subset, batch_size=batch, shuffle=False,
                                         num_workers=8, pin_memory=True)
    if mc_samples:
        mc = dropout(ResNet18(), p=0.1)
        # load base weights into the dropout-wrapped architecture: injection
        # renames only the final linear (linear.* -> linear.1.*)
        base_sd = model.state_dict()
        mc_sd = {(k.replace("linear.", "linear.1.") if k.startswith("linear.") else k): v
                 for k, v in base_sd.items()}
        mc.load_state_dict(mc_sd)
        mc.to(DEVICE).eval()
        for mod in mc.modules():
            if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
                mod.train()
        out = np.zeros((len(subset), 10, mc_samples), dtype=np.float32)
        torch.manual_seed(dseed("al-mc", *mc_seed_key))
        for s in range(mc_samples):
            off = 0
            for x, _ in loader:
                p = F.softmax(mc(x.to(DEVICE, non_blocking=True)), dim=1)
                out[off:off + p.shape[0], :, s] = p.cpu().numpy()
                off += p.shape[0]
        return out
    chunks = []
    for x, _ in loader:
        chunks.append(F.softmax(model(x.to(DEVICE, non_blocking=True)), dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


@torch.no_grad()
def _member_probs(members: list, idx: np.ndarray, batch: int = 1000) -> np.ndarray:
    """Stack member softmax probs -> (n, 10, M)."""
    out = np.zeros((len(idx), 10, len(members)), dtype=np.float32)
    for m, mem in enumerate(members):
        out[:, :, m] = forward_probs(mem, idx, batch=batch)
    return out


def _mi_from_samples(samples: np.ndarray) -> np.ndarray:
    """Mutual information H(mean) - mean(H) over the last axis of (n, K, S) probs."""
    mean = samples.mean(axis=2)
    h_mean = -(mean * np.log(np.clip(mean, 1e-12, None))).sum(axis=1)
    h_each = -(samples * np.log(np.clip(samples, 1e-12, None))).sum(axis=1).mean(axis=1)
    return h_mean - h_each


def _tu_from_samples(samples: np.ndarray) -> np.ndarray:
    """Total uncertainty = entropy of the mean prediction over (n, K, S)."""
    mean = samples.mean(axis=2)
    return -(mean * np.log(np.clip(mean, 1e-12, None))).sum(axis=1)


def _au_from_samples(samples: np.ndarray) -> np.ndarray:
    """Aleatoric = expected per-sample entropy over (n, K, S) (= TU - MI)."""
    return -(samples * np.log(np.clip(samples, 1e-12, None))).sum(axis=1).mean(axis=1)


def _score_from_samples(samples: np.ndarray, kind: str) -> np.ndarray:
    return {"eu": _mi_from_samples, "tu": _tu_from_samples, "au": _au_from_samples}[kind](samples)


LOSS_SUFFIX = {"zo": "zero_one", "br": "brier"}


def _score_by_loss(samples: np.ndarray, notion: str, loss: str) -> np.ndarray:
    """Loss-specific decomposition of (n, K, S) prob samples (fork conventions; tu = au + eu)."""
    m = samples.mean(axis=2)
    if loss == "zero_one":
        tu, au = 1.0 - m.max(axis=1), (1.0 - samples.max(axis=1)).mean(axis=1)
        eu = np.maximum(tu - au, 0.0)
    elif loss == "brier":
        tu, au = 1.0 - (m * m).sum(axis=1), (1.0 - (samples * samples).sum(axis=1)).mean(axis=1)
        c = samples - m[:, :, None]
        eu = (c * c).sum(axis=1).mean(axis=1)
    else:
        raise ValueError(loss)
    return {"eu": eu, "au": au, "tu": tu}[notion]


def _parse_loss_arm(strategy: str):
    """'<family>_<notion>_(zo|br)' -> (family, notion, loss); None for the other arms."""
    for suf, loss in LOSS_SUFFIX.items():
        if strategy.endswith("_" + suf):
            fam, notion = strategy[: -len(suf) - 1].rsplit("_", 1)
            return fam, notion, loss
    return None


PLAIN_FAMILIES = ("dropout", "dropconnect", "laplace", "ensemble")
LEGACY = ["random", "margin", "entropy", "least_confidence",
          "bald", "dropout_tu", "dropout_au", "laplace", "laplace_tu", "laplace_au",
          "ensemble", "ensemble_tu", "ensemble_au", "dropconnect_eu", "dropconnect_tu", "dropconnect_au",
          "evidential_eu", "evidential_tu", "evidential_tot", "ddu_eu", "ddu_au", "ddu_tu"]
LOSS_ARMS = [f"{f}_{n}_{s}" for f in PLAIN_FAMILIES for n in ("eu", "tu", "au") for s in ("zo", "br")]
LOSS_ARMS += [f"{f}_{n}_{s}" for f in ("evidential", "ddu") for n in ("au", "tu") for s in ("zo", "br")]
STRATEGIES = LEGACY + LOSS_ARMS


def _laplace_samples(model: nn.Module, labeled_idx: np.ndarray, pool_idx: np.ndarray,
                     seed: int, rnd: int, n_samples: int = 20) -> np.ndarray:
    """Post-hoc last-layer Laplace on the round model; glm prob samples (n, K, S)."""
    from laplace import Laplace  # noqa: PLC0415  (installed into the job env)

    ds = CIFAR10NoMD5(root=CIFAR_ROOT, train=True, transform=EVAL_TF)
    lab_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, labeled_idx.tolist()),
        batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
    la = Laplace(model, "classification",
                 subset_of_weights="last_layer", hessian_structure="kron")
    la.fit(lab_loader)
    la.optimize_prior_precision(method="marglik")
    pool_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, pool_idx.tolist()),
        batch_size=500, shuffle=False, num_workers=8, pin_memory=True)
    torch.manual_seed(dseed("al-laplace", seed, rnd))
    chunks = []
    with torch.no_grad():
        for x, _ in pool_loader:
            s = la.predictive_samples(x.to(DEVICE, non_blocking=True),
                                      pred_type="glm", n_samples=n_samples)
            chunks.append(s.permute(1, 2, 0).detach().cpu().numpy())  # (B, K, S)
    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.no_grad()
def _dropconnect_samples(model: nn.Module, pool_idx: np.ndarray, seed: int, rnd: int,
                         p: float = 0.1, n_samples: int = 20) -> np.ndarray:
    """Post-hoc probly dropconnect(p) injection; S stochastic passes -> (n, K, S).

    Follows the mc_dropout construction: inject into a fresh ResNet-18, load the round model's weights (with a key
    mapping in case the transform rewraps the Linear), dropconnect layers in train mode, everything else in eval mode.
    """
    from probly.method.dropconnect import dropconnect  # noqa: PLC0415

    dc = dropconnect(ResNet18(), p=p)
    base_sd = {k: v.cpu() for k, v in model.state_dict().items()}
    try:
        dc.load_state_dict(base_sd)
    except RuntimeError:
        dc_keys = set(dc.state_dict().keys())
        mapped = {}
        for k, v in base_sd.items():
            if k in dc_keys:
                mapped[k] = v
            elif k.startswith("linear.") and f"linear.1.{k.split('.', 1)[1]}" in dc_keys:
                mapped[f"linear.1.{k.split('.', 1)[1]}"] = v
            else:
                raise RuntimeError(f"cannot map key {k} into dropconnect module")
        dc.load_state_dict(mapped)
    dc.to(DEVICE).eval()
    for mod in dc.modules():
        if type(mod).__name__.lower().startswith("dropconnect"):
            mod.train()
    ds = CIFAR10NoMD5(root=CIFAR_ROOT, train=True, transform=EVAL_TF)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, pool_idx.tolist()),
        batch_size=1000, shuffle=False, num_workers=8, pin_memory=True)
    out = np.zeros((len(pool_idx), 10, n_samples), dtype=np.float32)
    torch.manual_seed(dseed("al-dropconnect", seed, rnd))
    for s in range(n_samples):
        off = 0
        for x, _ in loader:
            pr = F.softmax(dc(x.to(DEVICE, non_blocking=True)), dim=1)
            out[off:off + pr.shape[0], :, s] = pr.cpu().numpy()
            off += pr.shape[0]
    return out


def acquire(strategy: str, model: nn.Module, pool_idx: np.ndarray,
            n_acq: int, seed: int, rnd: int,
            labeled_idx: np.ndarray | None = None,
            members: list | None = None) -> np.ndarray:
    parsed = _parse_loss_arm(strategy)
    if parsed is not None and parsed[0] in PLAIN_FAMILIES:
        fam, notion, loss = parsed
        if fam == "ensemble":
            samples = _member_probs(members, pool_idx)
        elif fam == "laplace":
            samples = _laplace_samples(model, labeled_idx, pool_idx, seed, rnd)
        elif fam == "dropout":
            samples = forward_probs(model, pool_idx, mc_samples=20, mc_seed_key=("bald", seed, rnd))
        else:
            samples = _dropconnect_samples(model, pool_idx, seed, rnd)
        score = _score_by_loss(samples, notion, loss)
        return pool_idx[np.argsort(-score)[:n_acq]]
    if strategy in ("ensemble", "ensemble_tu", "ensemble_au"):
        samples = _member_probs(members, pool_idx)
        score = _score_from_samples(samples, {"ensemble": "eu", "ensemble_tu": "tu", "ensemble_au": "au"}[strategy])
        return pool_idx[np.argsort(-score)[:n_acq]]
    if strategy in ("laplace", "laplace_tu", "laplace_au"):
        samples = _laplace_samples(model, labeled_idx, pool_idx, seed, rnd)
        score = _score_from_samples(samples, {"laplace": "eu", "laplace_tu": "tu", "laplace_au": "au"}[strategy])
        return pool_idx[np.argsort(-score)[:n_acq]]
    if strategy == "least_confidence":
        probs = forward_probs(model, pool_idx)
        return pool_idx[np.argsort(probs.max(axis=1))[:n_acq]]  # lowest max-prob first
    if strategy in ("dropout_tu", "dropout_au"):
        samples = forward_probs(model, pool_idx, mc_samples=20,
                                mc_seed_key=("bald", seed, rnd))
        score = _score_from_samples(samples, "tu" if strategy == "dropout_tu" else "au")
        return pool_idx[np.argsort(-score)[:n_acq]]
    if strategy in ("dropconnect_eu", "dropconnect_tu", "dropconnect_au"):
        samples = _dropconnect_samples(model, pool_idx, seed, rnd)
        score = _score_from_samples(samples, strategy.rsplit("_", 1)[1])
        return pool_idx[np.argsort(-score)[:n_acq]]
    if strategy == "random":
        rng = np.random.default_rng(dseed("al-acq-random", seed, rnd))
        return pool_idx[rng.choice(len(pool_idx), size=n_acq, replace=False)]
    if strategy in ("margin", "entropy"):
        probs = forward_probs(model, pool_idx)
        if strategy == "margin":
            part = np.partition(probs, -2, axis=1)
            score = part[:, -1] - part[:, -2]           # small margin = acquire
            order = np.argsort(score)
        else:
            ent = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(axis=1)
            order = np.argsort(-ent)                    # high entropy = acquire
        return pool_idx[order[:n_acq]]
    if strategy == "bald":
        samples = forward_probs(model, pool_idx, mc_samples=20,
                                mc_seed_key=("bald", seed, rnd))
        mean = samples.mean(axis=2)
        h_mean = -(mean * np.log(np.clip(mean, 1e-12, None))).sum(axis=1)
        h_each = -(samples * np.log(np.clip(samples, 1e-12, None))).sum(axis=1).mean(axis=1)
        mi = h_mean - h_each
        return pool_idx[np.argsort(-mi)[:n_acq]]
    raise ValueError(strategy)


@torch.no_grad()
def test_accuracy(model: nn.Module) -> float:
    ds = CIFAR10NoMD5(root=CIFAR_ROOT, train=False, transform=EVAL_TF)
    loader = torch.utils.data.DataLoader(ds, batch_size=1000, shuffle=False,
                                         num_workers=8, pin_memory=True)
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(DEVICE, non_blocking=True)).argmax(1).cpu()
        correct += int((pred == y).sum())
        total += y.shape[0]
    return correct / total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--strategy", required=True,
                    choices=STRATEGIES)
    ap.add_argument("--n-members", type=int, default=5,
                    help="ensemble strategy: number of cold-trained members per round")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init-size", type=int, default=1000)
    ap.add_argument("--acq-size", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=200)  # paper's epoch budget
    ap.add_argument("--out-root", type=pathlib.Path, default=REB / "al")
    args = ap.parse_args()

    out = args.out_root / f"{args.strategy}_seed{args.seed}_n{args.init_size}+{args.acq_size}x{args.rounds}_e{args.epochs}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rng = np.random.default_rng(dseed("al-pool", args.seed))
    perm = rng.permutation(50000)
    labeled = np.sort(perm[:args.init_size])
    pool = np.sort(perm[args.init_size:])

    # --- ensemble strategies: their own M-member trajectory throughout ----
    # ensemble (EU/MI) and ensemble_tu (TU/entropy-of-mean) share the
    # cached round-0 members per seed; trajectories diverge from round 1.
    if args.strategy.startswith("ensemble"):
        import yaml  # noqa: PLC0415

        dataset_cfg = yaml.safe_load(
            (ARCHIVE / "experiments/epistemic_eval/configs/datasets/cifar10h.yaml").read_text())

        def train_members(lab: np.ndarray, rnd: int) -> list:
            members = []
            for m in range(args.n_members):
                if rnd == 0:
                    cache = args.out_root / "shared" / \
                        f"ens_round0_seed{args.seed}_n{args.init_size}_e{args.epochs}_m{m}.pth"
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    if cache.exists():
                        mem = ResNet18()
                        mem.load_state_dict(torch.load(cache, map_location="cpu")["state_dict"])
                        members.append(mem.to(DEVICE).eval())
                        continue
                tag = (f"ens-r0-m{m}-s{args.seed}" if rnd == 0
                       else f"{args.strategy}-r{rnd}-m{m}-s{args.seed}")
                mem = train_model(lab, args.seed, tag, args.epochs)
                if rnd == 0:
                    tmp = cache.with_suffix(f".tmp.{os.getpid()}")
                    torch.save({"state_dict": {k: v.cpu() for k, v in mem.state_dict().items()}}, tmp)
                    os.replace(tmp, cache)
                members.append(mem)
            return members

        def save_members(members: list, rnd: int) -> None:
            paths = []
            for m, mem in enumerate(members):
                p = out / f"round{rnd}_member{m}.pth"
                torch.save({"state_dict": {k: v.cpu() for k, v in mem.state_dict().items()},
                            "al": {"strategy": args.strategy, "round": rnd,
                                   "seed": args.seed, "member": m}}, p)
                paths.append(str(p))
            variant = dict(dataset_cfg)
            variant["ensemble_classifier_paths"] = paths
            (out / f"round{rnd}_ensemble_dataset.yaml").write_text(
                yaml.safe_dump(variant, sort_keys=True))

        def ens_test_acc(members: list) -> float:
            test_idx = np.arange(10000)
            probs = np.zeros((10000, 10, len(members)), dtype=np.float32)
            for m, mem in enumerate(members):
                probs[:, :, m] = forward_probs(mem, test_idx, train_split=False)
            preds = probs.mean(axis=2).argmax(1)
            labels_ds = CIFAR10NoMD5(root=CIFAR_ROOT, train=False, transform=EVAL_TF)
            labels = np.array(labels_ds.targets if hasattr(labels_ds, "targets")
                              else [labels_ds[i][1] for i in range(10000)])
            return float((preds == labels).mean())

        members = train_members(labeled, 0)
        save_members(members, 0)
        curve = [{"round": 0, "n_labeled": int(len(labeled)),
                  "test_acc": ens_test_acc(members), "wall_s": time.time() - t0}]
        print(f"round 0 (ensemble): acc {curve[-1]['test_acc']:.4f}", flush=True)
        for rnd in range(1, args.rounds + 1):
            t_r = time.time()
            acq = acquire(args.strategy, None, pool, args.acq_size, args.seed, rnd,
                          labeled_idx=labeled, members=members)
            labeled = np.sort(np.concatenate([labeled, acq]))
            pool = np.sort(np.setdiff1d(pool, acq, assume_unique=True))
            members = train_members(labeled, rnd)
            save_members(members, rnd)
            np.save(out / f"round{rnd}_acquired.npy", acq)
            acc = ens_test_acc(members)
            curve.append({"round": rnd, "n_labeled": int(len(labeled)),
                          "test_acc": acc, "wall_s": time.time() - t_r})
            print(f"round {rnd} (ensemble): n={len(labeled)} acc {acc:.4f} "
                  f"({time.time() - t_r:.0f}s)", flush=True)
        (out / "curve.json").write_text(json.dumps({
            "strategy": args.strategy, "seed": args.seed, "init_size": args.init_size,
            "acq_size": args.acq_size, "rounds": args.rounds, "epochs": args.epochs,
            "n_members": args.n_members, "curve": curve,
            "total_wall_s": time.time() - t0,
            "index_provenance": "CIFAR10NoMD5 train ordering (non-canonical), root " + CIFAR_ROOT,
            "stopping_rule": "fixed epoch budget, final-epoch state, all members"}, indent=1))
        print(f"DONE {out} total {time.time() - t0:.0f}s", flush=True)
        return 0

    # --- native-method strategies: train the method's own model class -----
    # evidential_eu/tu share a per-(family, seed) round-0 handle cache; ddu_eu likewise. Uses al_native.py: the fork's
    # own fit/extract with best-validation selection (the fork's convention, unlike the fixed-epoch plain arms).
    if args.strategy.startswith(("evidential", "ddu")):
        import al_native  # noqa: PLC0415  (same bridge/ directory)

        parsed = _parse_loss_arm(args.strategy)
        if parsed is not None:               # e.g. ddu_au_zo -> family ddu, key "au_zo"
            family, notion, loss = parsed
            score_key = f"{notion}_{ {'zero_one': 'zo', 'brier': 'br'}[loss] }"
        else:
            family = args.strategy.rsplit("_", 1)[0]
            score_key = args.strategy.rsplit("_", 1)[1]
        mod = al_native._module(family)

        def fit_cached_round0():
            cache = args.out_root / "shared" / \
                f"native_{family}_round0_seed{args.seed}_n{args.init_size}_e{args.epochs}.pth"
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.exists():
                return mod.load(cache)
            h = al_native.fit_native(family, labeled, args.seed, 0, args.epochs)
            tmp = cache.with_suffix(f".tmp.{os.getpid()}")
            mod.save(h, tmp)
            os.replace(tmp, cache)
            return h

        def save_round(handle, rnd):
            run_dir = pathlib.Path(str(REB / "al/regret" /
                                       f"20260725_al_{args.strategy}_seed{args.seed}_r{rnd}"))
            al_native.save_native_run(family, handle, run_dir, args.seed, {
                "built_by": "bridge/al_experiment.py (native AL arm)",
                "strategy": args.strategy, "round": rnd,
                "n_labeled": int(len(labeled))})

        handle = fit_cached_round0()
        save_round(handle, 0)
        curve = [{"round": 0, "n_labeled": int(len(labeled)),
                  "test_acc": al_native.native_test_accuracy(family, handle),
                  "wall_s": time.time() - t0}]
        print(f"round 0 ({args.strategy}): acc {curve[-1]['test_acc']:.4f}", flush=True)
        for rnd in range(1, args.rounds + 1):
            t_r = time.time()
            scores = al_native.score_native(family, handle, pool)[score_key]
            acq = pool[np.argsort(-scores)[:args.acq_size]]
            labeled = np.sort(np.concatenate([labeled, acq]))
            pool = np.sort(np.setdiff1d(pool, acq, assume_unique=True))
            handle = al_native.fit_native(family, labeled, args.seed, rnd, args.epochs)
            save_round(handle, rnd)
            np.save(out / f"round{rnd}_acquired.npy", acq)
            acc = al_native.native_test_accuracy(family, handle)
            curve.append({"round": rnd, "n_labeled": int(len(labeled)),
                          "test_acc": acc, "wall_s": time.time() - t_r})
            print(f"round {rnd} ({args.strategy}): n={len(labeled)} acc {acc:.4f} "
                  f"({time.time() - t_r:.0f}s)", flush=True)
        (out / "curve.json").write_text(json.dumps({
            "strategy": args.strategy, "seed": args.seed, "init_size": args.init_size,
            "acq_size": args.acq_size, "rounds": args.rounds, "epochs": args.epochs,
            "curve": curve, "total_wall_s": time.time() - t0,
            "stopping_rule": "fork-native best-val-loss selection (differs from "
                             "the fixed-epoch plain arms; documented asymmetry)",
            "index_provenance": "CIFAR10NoMD5 train ordering (non-canonical), root " + CIFAR_ROOT,
        }, indent=1))
        print(f"DONE {out} total {time.time() - t0:.0f}s", flush=True)
        return 0

    # Round-0 model: shared across single-model strategies (cache keyed by seed/recipe).
    shared = args.out_root / "shared" / f"round0_seed{args.seed}_n{args.init_size}_e{args.epochs}.pth"
    shared.parent.mkdir(parents=True, exist_ok=True)
    if shared.exists():
        model = ResNet18()
        model.load_state_dict(torch.load(shared, map_location="cpu")["state_dict"])
        model.to(DEVICE).eval()
        print(f"round 0: loaded shared model {shared.name}", flush=True)
    else:
        # Under a parallel per-strategy launch this check races, so round 0 is trained in a separate job on which the
        # trajectory arrays depend (al_round0.sbatch, sbatch --dependency=afterok); the atomic tmp+replace below
        # prevents partially written reads.
        print(f"round 0: training on {len(labeled)} points", flush=True)
        model = train_model(labeled, args.seed, f"shared-r0-s{args.seed}", args.epochs)
        tmp = shared.with_suffix(f".tmp.{os.getpid()}")
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "al": {"round": 0, "seed": args.seed, "n_labeled": len(labeled)}}, tmp)
        os.replace(tmp, shared)

    curve = [{"round": 0, "n_labeled": int(len(labeled)),
              "test_acc": test_accuracy(model), "wall_s": time.time() - t0}]
    print(f"round 0: acc {curve[-1]['test_acc']:.4f}", flush=True)

    for rnd in range(1, args.rounds + 1):
        t_r = time.time()
        acq = acquire(args.strategy, model, pool, args.acq_size, args.seed, rnd,
                      labeled_idx=labeled)
        labeled = np.sort(np.concatenate([labeled, acq]))
        pool = np.sort(np.setdiff1d(pool, acq, assume_unique=True))
        model = train_model(labeled, args.seed,
                            f"{args.strategy}-r{rnd}-s{args.seed}", args.epochs)
        acc = test_accuracy(model)
        ck = out / f"round{rnd}_model.pth"
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "al": {"strategy": args.strategy, "round": rnd, "seed": args.seed,
                           "n_labeled": int(len(labeled)), "epochs": args.epochs}}, ck)
        np.save(out / f"round{rnd}_acquired.npy", acq)
        curve.append({"round": rnd, "n_labeled": int(len(labeled)), "test_acc": acc,
                      "wall_s": time.time() - t_r})
        print(f"round {rnd}: n={len(labeled)} acc {acc:.4f} ({time.time() - t_r:.0f}s)", flush=True)

    (out / "curve.json").write_text(json.dumps({
        "strategy": args.strategy, "seed": args.seed, "init_size": args.init_size,
        "acq_size": args.acq_size, "rounds": args.rounds, "epochs": args.epochs,
        "curve": curve, "total_wall_s": time.time() - t0,
        "index_provenance": "indices refer to the fork's CIFAR10NoMD5 TRAIN "
                            "ordering (class-grouped, NOT canonical torchvision "
                            "order; see cifar10_canonical.py) with root "
                            + CIFAR_ROOT,
        "stopping_rule": "fixed epoch budget, final-epoch state, identical for "
                         "every strategy/round (no val split; differs from the "
                         "paper's best-val-loss basecls selection)"}, indent=1))
    print(f"DONE {out} total {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
