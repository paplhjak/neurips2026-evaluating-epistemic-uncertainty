"""Choose the SWAG learning rate and collection window for DCIC on validation data.

The configuration is chosen by the validation log-loss of the SWAG predictive on the DCIC 10% validation split of the
non-test folds (the split the base network uses for early stopping), never on test data. Candidates: constant lr in
{3e-3, 1e-2, 3e-2} x collection window {all 40 epochs,
last 20}. One SGD trajectory per lr serves both windows: two upstream SWAG collectors (probly.method.swag) receive the
same end-of-epoch weights, the 'all' collector from epoch 1, the 'last20' collector from epoch 21.

Everything else is the SWAG of dcic_bench_up.py: the base network (native recipe, same seed), 40 epochs of SGD
(momentum 0.9, wd 1e-4, batch 32, fp32), max_rank 20, scale 0.5, 30 draws with BatchNorm re-estimated on the augmented
training rows. Writes one JSON per (dataset, seed, labels, lr) to $EUEVAL_WORKDIR/reports/dcic_up_swag_select/ with
the accuracy, the NLL of the majority label, the cross-entropy to the annotator distribution p* and the mean mutual
information of the base network, the final SGD iterate, SWA and SWAG, on validation and test data. The task list
tasks/dcic_swag_select.txt covers Benthic and Pig, seed 1, one label per image; the chosen configuration (lr 1e-2,
all 40 epochs) is the default of dcic_bench_up.py.

Upstream environment:
    PYTHONPATH=$EUEVAL_PROBLY_UPSTREAM/src $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python dcic_swag_select.py \
        --dataset benthic --seed 1 --lr 1e-2
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import dcic_bench_up as UP  # noqa: E402  (asserts nothing on import; main() below asserts the upstream env)
from dcic_bench_up import DB, DEVICE, bench_train, bench_tf, bench_builders, bench_utils, dseed  # noqa: E402
from probly.method.swag import collect_swag, swag  # noqa: E402

OUT = UP.REB / "reports/dcic_up_swag_select"


def ent(p):
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(1)


def summarize(logp_draws: np.ndarray, hard: np.ndarray, p: np.ndarray) -> dict:
    """logp_draws (n, K, S) log-probabilities of S draws (S = 1 for a single network)."""
    pr = np.exp(logp_draws.astype(np.float64))
    mean = pr.mean(2)
    logm = np.log(np.clip(mean, 1e-12, None))
    mi = ent(mean) - np.mean([ent(pr[:, :, s]) for s in range(pr.shape[2])], axis=0)
    return {"acc": float((mean.argmax(1) == hard).mean()), "nll": float(-logm[np.arange(len(hard)), hard].mean()),
            "ce_pstar": float(-(p * logm).sum(1).mean()), "mi_mean": float(mi.mean())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--train-labels", choices=DB.TRAIN_LABELS, default="majority")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--window-start", type=int, default=21)
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()
    UP.assert_upstream()
    key, seed, W, tl = args.dataset, args.seed, args.num_workers, args.train_labels
    soft = tl == "soft"
    t0 = time.time()
    fold, train_idx, test_idx = DB.fold_split(key, seed)
    train_rows, val_rows = DB.train_val_split(train_idx, seed)
    ann = DB._parse_annotations(key)
    K = ann[3]
    DB.patch_benchmark(key, K)
    cfg = DB.make_cfg("swag", key, seed, 100, W, train_labels=tl)
    if soft:
        import dcic_soft_labels  # noqa: PLC0415
        dcic_soft_labels.install(bench_train, bench_tf, bench_builders, class_counts=None)
    # base: identical seeds and loaders to dcic_bench_up.fit_swag
    train_loader = DB.make_loader(key, train_rows, train=True, batch_size=32, workers=W,
                                  seed=dseed("dcic-bench-shuffle", key, seed, "swag"), soft_targets=soft)
    val_loader = DB.make_loader(key, val_rows, train=False, batch_size=64, workers=W, soft_targets=soft)
    bench_utils.set_seed(dseed("dcic-bench-fit", "swag", key, seed, "swag"))
    base = DB._get_base_model("tv_resnet18", K).to(DEVICE)
    run = DB.wandb.init(mode="disabled", project="dcic_swag_select")
    bench_train._training_loop(base, train_loader, val_loader, cfg, DEVICE, run, bench_train._build_train_kwargs(cfg),
                               train_fn=DB.train_epoch_cross_entropy, val_fn=DB.validate_cross_entropy)
    run.finish()
    splits = {"val": val_rows, "test": test_idx}
    hard = {s: ann[1][r].argmax(1) for s, r in splits.items()}
    pst = {s: ann[1][r] for s, r in splits.items()}

    @torch.no_grad()
    def predict_states(model, states) -> dict:
        model.eval()
        out = {}
        for s, rows in splits.items():
            chunks = []
            for x, _ in DB.make_loader(key, rows, train=False, batch_size=128, workers=W):
                x = x.to(DEVICE, non_blocking=True)
                chunks.append(np.stack([F.log_softmax(torch.func.functional_call(model, st, (x,)).float(), dim=1)
                                        .cpu().numpy() for st in states], axis=2))
            out[s] = np.concatenate(chunks, axis=0)
        return out

    def state(m):
        return {k: v.detach().clone() for k, v in m.state_dict().items()}

    res = {"dataset": key, "seed": seed, "train_labels": UP.KIND[tl], "lr": args.lr, "epochs": args.epochs,
           "window_start": args.window_start, "n_train": int(len(train_rows)), "n_val": int(len(val_rows)),
           "n_test": int(len(test_idx)), "probly_commit": UP.PROBLY_COMMIT}
    pb = predict_states(base, [state(base)])
    res["base"] = {s: summarize(pb[s], hard[s], pst[s]) for s in splits}
    print(f"base {res['base']}", flush=True)

    sw_all = swag(base, max_rank=20, scale=0.5).to(DEVICE)
    sw_last = swag(base, max_rank=20, scale=0.5).to(DEVICE)
    opt = torch.optim.SGD(sw_all.model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    loader = DB.make_loader(key, train_rows, train=True, batch_size=32, workers=W,
                            seed=dseed("dcic-up-swag-shuffle", key, seed), soft_targets=soft)
    losses = []
    for epoch in range(args.epochs):
        sw_all.model.train()
        tot, nb = 0.0, 0
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            loss = F.cross_entropy(sw_all.model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        if not np.isfinite(tot):
            res["diverged_at_epoch"] = epoch + 1
            break
        collect_swag(sw_all)
        if epoch + 1 >= args.window_start:
            sw_last.collect(parameters_to_vector(sw_all.model.parameters()).detach())
        losses.append(tot / max(nb, 1))
        print(f"epoch {epoch + 1} loss {losses[-1]:.4f}", flush=True)
    res["epoch_loss"] = losses
    if "diverged_at_epoch" in res:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{key}_s{seed}_{UP.KIND[tl]}_lr{args.lr:g}.json").write_text(json.dumps(res, indent=1))
        print(f"diverged at epoch {res['diverged_at_epoch']}", flush=True)
        return 0
    ps = predict_states(sw_all.model, [state(sw_all.model)])
    res["final_sgd"] = {s: summarize(ps[s], hard[s], pst[s]) for s in splits}

    for name, sw in (("all", sw_all), ("last20", sw_last)):
        sw.load_mean_parameters()
        torch.optim.swa_utils.update_bn(DB.make_loader(key, train_rows, train=True, batch_size=64, workers=W,
                                                       seed=dseed("dcic-up-swag-bn", key, seed, "swa"),
                                                       soft_targets=soft), sw.model, device=DEVICE)
        pa = predict_states(sw.model, [state(sw.model)])
        states = []
        for s in range(args.samples):
            torch.manual_seed(dseed("dcic-up-swag-sample", key, seed, s))
            sw.sample_parameters()
            torch.optim.swa_utils.update_bn(DB.make_loader(key, train_rows, train=True, batch_size=64, workers=W,
                                                           seed=dseed("dcic-up-swag-bn", key, seed, s),
                                                           soft_targets=soft), sw.model, device=DEVICE)
            states.append(state(sw.model))
        pd = predict_states(sw.model, states)
        res[f"swa_{name}"] = {s: summarize(pa[s], hard[s], pst[s]) for s in splits}
        res[f"swag_{name}"] = {s: summarize(pd[s], hard[s], pst[s]) for s in splits}
        res[f"swag_{name}"]["collected"] = int(sw.num_collected)
        print(f"{name}: SWA {res[f'swa_{name}']} SWAG {res[f'swag_{name}']}", flush=True)
        del states
        torch.cuda.empty_cache()
    res["wall_s"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{key}_s{seed}_{UP.KIND[tl]}_lr{args.lr:g}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out} ({res['wall_s']:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
