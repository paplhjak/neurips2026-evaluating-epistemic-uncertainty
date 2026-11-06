"""SWAG active-learning arms on CIFAR-10 (regret on CIFAR-10H).

Per round: the plain ResNet-18 is trained from scratch on the labeled subset with the fixed recipe of the
active-learning runs (the code path and seeds of the plain arms in al_experiment.py: SGD 0.1, cosine, 200 epochs,
fp32), then the SWAG protocol of the static evaluation is applied to it (swag_controlled.py: continued SGD at the
constant lr 0.05 for 40 epochs, one SWAG collect per epoch, rank 20, S = 30 posterior samples at scale 1.0, per-sample
BatchNorm re-estimation on the augmented labeled set). The pool is scored with the mutual information of the posterior
samples (swag_eu) or the entropy of their mean (swag_tu); the same samples on the CIFAR-10 test set are exported as a
fork-schema predictions.npz (logits (N, K, 30)) for the regret stages.

Round 0 reuses the plain arms' shared round-0 model (al/prod/shared/round0_seed{S}_n1000_e200.pth, al_round0.sbatch);
its SWAG samples are cached once per seed and shared by the arms.

Benchmark env only (PYTHONPATH=$EUEVAL_PROBLY_BENCH/src $EUEVAL_PROBLY_BENCH/.venv/bin/python); imports al_bench.py
(dataset class, seeds, run-dir writer) and swag.py.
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
import torch.nn.functional as F
import yaml
from torch import nn
from torchvision import transforms as T1

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import al_bench  # noqa: E402
import swag as swag_lib  # noqa: E402
from probly_benchmark.resnet import ResNet18  # noqa: E402  (identical to the fork's)

REB = al_bench.REB
ARCHIVE = al_bench.ARCHIVE
CIFAR_ROOT = al_bench.CIFAR_ROOT
DEVICE = al_bench.DEVICE
dseed = al_bench.dseed
CIFAR10NoMD5 = al_bench.CIFAR10NoMD5

NORM = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.201))  # al_experiment.py values
TRAIN_TF = T1.Compose([T1.RandomCrop(32, padding=4), T1.RandomHorizontalFlip(),
                       T1.ToTensor(), T1.Normalize(*NORM)])
EVAL_TF = T1.Compose([T1.ToTensor(), T1.Normalize(*NORM)])

al_bench.METHODS["swag"] = ("swag", "logits_nks", {}, "swag")


def train_plain(labeled_idx: np.ndarray, seed: int, tag: str, epochs: int, workers: int) -> nn.Module:
    """Train a fresh ResNet-18 from scratch (the recipe of al_experiment.train_model)."""
    torch.manual_seed(dseed("al-init", tag, seed))
    model = ResNet18().to(DEVICE)
    train_ds = CIFAR10NoMD5(CIFAR_ROOT, train=True, transform=TRAIN_TF)
    subset = torch.utils.data.Subset(train_ds, labeled_idx.tolist())
    gen = torch.Generator().manual_seed(dseed("al-shuffle", tag, seed))
    loader = torch.utils.data.DataLoader(subset, batch_size=128, shuffle=True,
                                         num_workers=workers, pin_memory=True, generator=gen)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=False)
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
def _logits(model: nn.Module, loader) -> np.ndarray:
    model.eval()
    chunks = [model(x.to(DEVICE, non_blocking=True)).detach().float().cpu().numpy() for x, _ in loader]
    return np.concatenate(chunks, axis=0)


def swag_phase(model: nn.Module, labeled_idx: np.ndarray, pool_idx: np.ndarray, test_idx: np.ndarray,
               seed: int, tag: str, *, epochs: int, lr: float, rank: int, n_samples: int,
               workers: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Continued SGD at constant lr + SWAG collection, then S posterior samples.

    Returns (pool_logits (n_pool, K, S), test_logits (n_test, K, S), info).
    """
    train_ds = CIFAR10NoMD5(CIFAR_ROOT, train=True, transform=TRAIN_TF)
    labeled_subset = torch.utils.data.Subset(train_ds, labeled_idx.tolist())
    gen = torch.Generator().manual_seed(dseed("swag-shuffle", tag, seed))
    train_loader = torch.utils.data.DataLoader(labeled_subset, batch_size=128, shuffle=True,
                                               num_workers=workers, pin_memory=True, generator=gen)
    g_bn = torch.Generator()
    bn_loader = torch.utils.data.DataLoader(labeled_subset, batch_size=512, shuffle=False,
                                            num_workers=workers, pin_memory=True, generator=g_bn)
    pool_loader = al_bench_loader(pool_idx, True, workers)
    test_loader = al_bench_loader(test_idx, False, workers)

    n_params = sum(p.numel() for p in model.parameters())
    sw = swag_lib.SWAG(n_params, max_rank=rank)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=False)
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        total, nb = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
            nb += 1
        sw.collect(model)
        if epoch % max(1, epochs // 4) == 0 or epoch == epochs - 1:
            print(f"    [{tag}] swag epoch {epoch + 1}/{epochs} lr {lr} loss {total / max(nb, 1):.4f} "
                  f"rank {sw.rank} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    g_sample = torch.Generator().manual_seed(dseed("swag-sample", tag, seed))
    dev = sw.deviation_matrix()
    pool_logits = np.zeros((len(pool_idx), 10, n_samples), dtype=np.float32)
    test_logits = np.zeros((len(test_idx), 10, n_samples), dtype=np.float32)
    for s in range(n_samples):
        theta = sw.sample(scale=1.0, generator=g_sample, deviation_matrix=dev)
        swag_lib.load_flat_params(model, theta)
        g_bn.manual_seed(dseed("swag-bn", tag, seed, s))
        swag_lib.update_bn(model, bn_loader, DEVICE)
        pool_logits[:, :, s] = _logits(model, pool_loader)
        test_logits[:, :, s] = _logits(model, test_loader)
    # leave the model at the SWA mean (BN re-estimated) for checkpointing
    swag_lib.load_flat_params(model, sw.mean)
    g_bn.manual_seed(dseed("swag-bn", tag, seed, "swa"))
    swag_lib.update_bn(model, bn_loader, DEVICE)
    info = {"swag_epochs": epochs, "lr_constant": lr, "rank": sw.rank, "collected": sw.n,
            "samples": n_samples, "scale": 1.0, "swag_wall_s": time.time() - t0}
    return pool_logits, test_logits, info


def al_bench_loader(idx, train_split, workers):
    ds = CIFAR10NoMD5(CIFAR_ROOT, train=train_split, transform=EVAL_TF)
    return torch.utils.data.DataLoader(torch.utils.data.Subset(ds, np.asarray(idx).tolist()),
                                       batch_size=1000, shuffle=False, num_workers=workers, pin_memory=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True,
                    choices=[f"swag_{n}{s}" for n in ("eu", "tu", "au") for s in ("", "_zo", "_br")])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init-size", type=int, default=1000)
    ap.add_argument("--acq-size", type=int, default=1000)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--swag-epochs", type=int, default=40)
    ap.add_argument("--swag-lr", type=float, default=0.05)
    ap.add_argument("--swag-rank", type=int, default=20)
    ap.add_argument("--swag-samples", type=int, default=30)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--out-root", type=pathlib.Path, default=REB / "al/prod")
    ap.add_argument("--regret-prefix", default=al_bench.DATE)
    ap.add_argument("--regret-root", type=pathlib.Path, default=al_bench.REGRET_ROOT)
    args = ap.parse_args()
    al_bench.DATE = args.regret_prefix
    al_bench.REGRET_ROOT = args.regret_root
    arm = args.arm
    _label, score_key, acq_loss = al_bench.parse_arm(arm)
    W = args.num_workers
    swag_kw = dict(epochs=args.swag_epochs, lr=args.swag_lr, rank=args.swag_rank,
                   n_samples=args.swag_samples, workers=W)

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

    def export(test_logits, rnd, n_labeled, info):
        payload = {"logits": test_logits.astype(np.float32)}
        _, _, mean = al_bench.scores_from_payload(payload)
        acc = float((mean.argmax(1) == test_labels).mean())
        rd = al_bench.write_regret_run("swag", arm, args.seed, rnd, payload, n_labeled, dataset_cfg, acc)
        meta = json.loads((rd / "meta.json").read_text())
        meta["swag_protocol"] = info
        (rd / "meta.json").write_text(json.dumps(meta, indent=1))
        return acc

    # ---- round 0: shared plain model, SWAG samples cached per seed -------
    shared = args.out_root / "shared" / f"round0_seed{args.seed}_n{args.init_size}_e{args.epochs}.pth"
    cache = args.out_root / "shared" / (f"swag_round0_seed{args.seed}_n{args.init_size}_e{args.epochs}"
                                        f"_sw{args.swag_epochs}x{args.swag_samples}.npz")
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        blob = np.load(cache)
        pool_logits, test_logits = blob["pool_logits"], blob["test_logits"]
        info = json.loads(str(blob["info"]))
        if not np.array_equal(blob["pool_idx"], pool):
            raise RuntimeError("cached round-0 pool does not match this seed's pool")
        print(f"round 0: loaded cached SWAG samples {cache.name}", flush=True)
    else:
        model = ResNet18()
        if shared.exists():
            model.load_state_dict(torch.load(shared, map_location="cpu")["state_dict"])
            model.to(DEVICE).eval()
            print(f"round 0: loaded shared plain model {shared.name}", flush=True)
        else:
            print(f"round 0: training plain model on {len(labeled)} points", flush=True)
            model = train_plain(labeled, args.seed, f"shared-r0-s{args.seed}", args.epochs, W)
            tmp = shared.with_suffix(f".tmp.{os.getpid()}")
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "al": {"round": 0, "seed": args.seed, "n_labeled": len(labeled)}}, tmp)
            os.replace(tmp, shared)
        pool_logits, test_logits, info = swag_phase(model, labeled, pool, test_idx, args.seed,
                                                    f"swag-r0-s{args.seed}", **swag_kw)
        tmp = cache.with_suffix(f".tmp.{os.getpid()}.npz")
        np.savez(tmp, pool_logits=pool_logits, test_logits=test_logits, pool_idx=pool,
                 info=json.dumps(info))
        os.replace(tmp, cache)
    acc0 = export(test_logits, 0, len(labeled), info)
    curve = [{"round": 0, "n_labeled": int(len(labeled)), "test_acc": acc0, "wall_s": time.time() - t0}]
    print(f"round 0 ({arm}): acc {acc0:.4f}", flush=True)

    for rnd in range(1, args.rounds + 1):
        t_r = time.time()
        eu, tu, _ = al_bench.scores_from_payload({"logits": pool_logits})
        score = (al_bench.scores_for_loss({"logits": pool_logits}, acq_loss)[score_key] if acq_loss
                 else al_bench.all_scores({"logits": pool_logits})[score_key])
        print(f"    scores r{rnd}: pool logits {pool_logits.shape}  eu mean {eu.mean():.4f} sd {eu.std():.4f} "
              f"tu mean {tu.mean():.4f} sd {tu.std():.4f}", flush=True)
        acq = pool[al_bench.top_k_random_ties(score, args.acq_size, dseed("al-bench-ties", arm, args.seed, rnd))]
        labeled = np.sort(np.concatenate([labeled, acq]))
        pool = np.sort(np.setdiff1d(pool, acq, assume_unique=True))
        model = train_plain(labeled, args.seed, f"{arm}-r{rnd}-s{args.seed}", args.epochs, W)
        plain_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        pool_logits, test_logits, info = swag_phase(model, labeled, pool, test_idx, args.seed,
                                                    f"{arm}-r{rnd}-s{args.seed}", **swag_kw)
        torch.save({"state_dict": plain_sd,
                    "swa_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                    "al": {"strategy": arm, "round": rnd, "seed": args.seed,
                           "n_labeled": int(len(labeled)), "epochs": args.epochs, "swag": info}},
                   out / f"round{rnd}_model.pth")
        np.save(out / f"round{rnd}_acquired.npy", acq)
        acc = export(test_logits, rnd, len(labeled), info)
        curve.append({"round": rnd, "n_labeled": int(len(labeled)), "test_acc": acc,
                      "wall_s": time.time() - t_r})
        print(f"round {rnd} ({arm}): n={len(labeled)} acc {acc:.4f} ({time.time() - t_r:.0f}s)", flush=True)

    (out / "curve.json").write_text(json.dumps({
        "strategy": arm, "seed": args.seed, "init_size": args.init_size, "acq_size": args.acq_size,
        "rounds": args.rounds, "epochs": args.epochs, "curve": curve, "total_wall_s": time.time() - t0,
        "learner": "plain ResNet-18 (AL recipe, fixed 200 epochs) + SWAG continued phase "
                   f"({args.swag_epochs} epochs at lr {args.swag_lr}, rank {args.swag_rank}, "
                   f"S={args.swag_samples}, per-sample BN update)",
        "score": (f"{score_key} under the {acq_loss} decomposition of the SWAG samples" if acq_loss else
                  {"eu": "mutual information over SWAG samples",
                   "tu": "entropy of the SWAG posterior mean",
                   "au": "expected entropy over SWAG samples (aleatoric)"}[score_key]),
        "acquisition_loss": acq_loss or "cross_entropy",
        "stopping_rule": "fixed epoch budget, final-epoch state (plain arms convention) + fixed SWAG budget",
        "index_provenance": "CIFAR10NoMD5 train ordering (non-canonical), root " + CIFAR_ROOT,
    }, indent=1))
    print(f"DONE {out} total {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
