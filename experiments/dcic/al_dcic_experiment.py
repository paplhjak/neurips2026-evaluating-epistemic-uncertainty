"""Driver of one DCIC active-learning trajectory: one dataset, one acquisition strategy, one seed.

Uses al_dcic.py for data, training and scoring; al_dcic.sbatch runs it and then evaluates the regret of every
round's model with the epistemic-eval fork ($EUEVAL_PROBLY_RECORD). The output directory
<out-root>/<dataset>_<strategy>_seed<s>_n<init>+<acq>x<rounds> (default --out-root $EUEVAL_WORKDIR/al_dcic/prod)
holds the per-round checkpoints, round<r>_acquired.npy (dataset indices of the acquired batch) and curve.json (test
accuracy per round and, for every acquired batch, the mean and median of H(p*) and KL(p*||h) under the current
model). Round-0 models are cached in <out-root>/shared/ and reused by all strategies of one (dataset, seed). The
structure follows the CIFAR-10 active-learning driver (al_experiment.py).

Protocol:
- Pool: the seed's four non-test DCIC folds (the test fold rotates with the seed, as in the fork's pick_test_fold
  and the per-seed oracle runs). The initial labeled set is drawn with dseed and shared across strategies. Default
  budget: 500 initial labels plus 500 per round for 8 rounds; the model is retrained from its initialization after
  every round.
- Training: every arm uses the DCIC recipe (torchvision ResNet-18 with ImageNet weights, AdamW 3e-4, wd 1e-4,
  batch 32, cosine, 100 epochs, early stopping with patience 20 on a 10% validation split of the labeled subset,
  horizontal flip, 224 px, num_workers 0, cross-entropy against the annotator distribution), except the evidential
  and DDU arms, which use the fork's own DCIC training of these methods (SGD lr 3e-3, momentum 0.9, wd 1e-4,
  cosine, method_overrides applied as in fit_uncertainty, state of the best validation loss, no early stopping),
  as in the static evaluation.
- Strategies (18):
    heuristics:      random | margin | entropy | least_confidence
    inserted layers: dropout_eu/tu, dropconnect_eu/tu   (p=0.1, S=20)
    post hoc:        laplace_eu/tu   (last-layer KRON, GLM predictive, S=20)
    ensembles:       ensemble_eu/tu  (M=5 members trained per round)
    native:          evidential_eu/tu, ddu_eu           (fork fit/extract)
    true quantities: oracle_eu = KL(p*||h) (E*), oracle_au = H(p*) (A*),
                     oracle_tu = CE(p*, h) (T*)
  Score-based arms acquire the --acq-size pool points with the highest uncertainty; random draws uniformly.
- Per-round outputs:
    plain arms:    round{r}_model.pth {"state_dict", "al"} (round 0 shared
                   at shared/{ds}_round0_seed{S}_n{init}.pth), evaluated by
                   fit_uncertainty --classifier-state-dict-path with the
                   mc_dropout method (loaded, not retrained)
    ensemble arms: round{r}_member{m}.pth x5 and round{r}_ensemble_dataset.yaml
                   (the ensemble_classifier_paths variant, path 1 of fit_uncertainty)
    native arms:   run directories in the pipeline's layout under
                   <out-root>/../regret/20260726_aldcic_{ds}_{strategy}_seed{S}_r{r}
                   (the names that al_dcic.sbatch evaluates)
    all arms:      round{r}_acquired.npy and the acquisition statistics in curve.json
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import al_dcic  # noqa: E402  (puts the fork on sys.path)
from al_dcic import REB, dseed  # noqa: E402

#: Run-name prefix of the regret run directories; it must equal the prefix in
#: al_dcic.sbatch, whose evaluation loop builds the same names.
REGRET_TAG = "20260726_aldcic"

PLAIN_STRATEGIES = (
    "random", "margin", "entropy", "least_confidence",
    "dropout_eu", "dropout_tu", "dropconnect_eu", "dropconnect_tu",
    "laplace_eu", "laplace_tu",
    "oracle_eu", "oracle_au", "oracle_tu",
)
ENSEMBLE_STRATEGIES = ("ensemble_eu", "ensemble_tu")
NATIVE_STRATEGIES = ("evidential_eu", "evidential_tu", "ddu_eu")
ALL_STRATEGIES = PLAIN_STRATEGIES + ENSEMBLE_STRATEGIES + NATIVE_STRATEGIES


def acquire_plain(strategy: str, model, dataset_key: str, pool: np.ndarray,
                  labeled: np.ndarray, h_pool: np.ndarray, n_acq: int,
                  seed: int, rnd: int) -> np.ndarray:
    """Top-n_acq pool rows under the strategy's score (all deterministic).

    ``h_pool`` is the (n_pool, K) softmax of the round model; the softmax
    heuristics and the true quantities use it, so every arm scores the
    predictive distribution that the acquisition statistics describe.
    """
    if strategy == "random":
        rng = np.random.default_rng(dseed("aldcic-acq-random", dataset_key, seed, rnd))
        return pool[rng.choice(len(pool), size=n_acq, replace=False)]
    if strategy == "least_confidence":
        return pool[np.argsort(h_pool.max(axis=1))[:n_acq]]      # lowest max-prob
    if strategy == "margin":
        part = np.partition(h_pool, -2, axis=1)
        return pool[np.argsort(part[:, -1] - part[:, -2])[:n_acq]]  # smallest margin
    if strategy == "entropy":
        return pool[np.argsort(-al_dcic.entropy(h_pool))[:n_acq]]
    if strategy in ("dropout_eu", "dropout_tu"):
        samples = al_dcic.dropout_samples(model, dataset_key, pool,
                                          seed_key=(dataset_key, strategy, seed, rnd))
        score = (al_dcic.mi_from_samples(samples) if strategy == "dropout_eu"
                 else al_dcic.tu_from_samples(samples))
        return pool[np.argsort(-score)[:n_acq]]
    if strategy in ("dropconnect_eu", "dropconnect_tu"):
        samples = al_dcic.dropconnect_samples(model, dataset_key, pool, seed, rnd)
        score = (al_dcic.mi_from_samples(samples) if strategy == "dropconnect_eu"
                 else al_dcic.tu_from_samples(samples))
        return pool[np.argsort(-score)[:n_acq]]
    if strategy in ("laplace_eu", "laplace_tu"):
        samples = al_dcic.laplace_samples(model, dataset_key, labeled, pool, seed, rnd)
        score = (al_dcic.mi_from_samples(samples) if strategy == "laplace_eu"
                 else al_dcic.tu_from_samples(samples))
        return pool[np.argsort(-score)[:n_acq]]
    if strategy in ("oracle_eu", "oracle_au", "oracle_tu"):
        score = al_dcic.oracle_scores(dataset_key, pool, h_pool)[strategy.rsplit("_", 1)[1]]
        return pool[np.argsort(-score)[:n_acq]]
    raise ValueError(strategy)


def write_curve(out: pathlib.Path, args, curve: list, t0: float, extra: dict) -> None:
    """Write curve.json: the schema of al_experiment, a dataset field and the acquisition statistics."""
    payload = {
        "dataset": args.dataset, "strategy": args.strategy, "seed": args.seed,
        "init_size": args.init_size, "acq_size": args.acq_size,
        "rounds": args.rounds, "epochs": args.epochs,
        "curve": curve, "total_wall_s": time.time() - t0,
        "index_provenance": (
            "indices refer to the fork _DeterministicDCIC ordering over "
            f"{al_dcic.dcic_name(args.dataset)}: first-appearance order of "
            "image_path in annotations.json (probly/datasets/torch.py:147-161, "
            "preserved by dcic.py:186); class columns sorted by str(label) "
            f"(dcic.py:178-184); data root {al_dcic.DATA_ROOT}"),
        "p_star_provenance": (
            "acquisition diagnostics + oracle arms read the transform-free "
            "loader's row-stochastic vote histograms -- the identical source "
            "prepare_dcic_p_star.py:84-87 saves as the per-seed test sidecars"),
    }
    payload.update(extra)
    (out / "curve.json").write_text(json.dumps(payload, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=list(al_dcic.DATASETS))
    ap.add_argument("--strategy", required=True, choices=list(ALL_STRATEGIES))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--init-size", type=int, default=500)
    ap.add_argument("--acq-size", type=int, default=500)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=None,
                    help="epoch budget; default = the recipe/method_overrides 100")
    ap.add_argument("--n-members", type=int, default=5,
                    help="ensemble arms: cold members per round (fork n_members: 5)")
    ap.add_argument("--out-root", type=pathlib.Path, default=REB / "al_dcic/prod")
    args = ap.parse_args()

    ds = args.dataset
    if args.epochs is None:
        args.epochs = al_dcic.recipe_hparams(al_dcic.load_dataset_cfg(ds))["epochs"]

    # The names must match OUT and the shared round-0 checkpoint path in al_dcic.sbatch.
    out = args.out_root / f"{ds}_{args.strategy}_seed{args.seed}_n{args.init_size}+{args.acq_size}x{args.rounds}"
    out.mkdir(parents=True, exist_ok=True)
    regret_root = args.out_root.parent / "regret"       # the regret root that al_dcic.sbatch evaluates
    t0 = time.time()

    test_fold, train_pool, test_idx = al_dcic.splits(ds, args.seed)
    labeled, pool = al_dcic.initial_pool(ds, args.seed, args.init_size)
    if args.rounds * args.acq_size > len(pool):
        raise ValueError(f"budget {args.rounds}x{args.acq_size} exceeds pool {len(pool)}")
    print(f"{ds} seed {args.seed}: test fold {test_fold} ({len(test_idx)} rows), "
          f"pool {len(pool)}, init {len(labeled)}", flush=True)
    base_extra = {"test_fold": test_fold, "n_test": int(len(test_idx))}

    # --- ensemble arms: an M-member trajectory throughout ---------------
    # The members are trained with the recipe of the plain arms (train_plain),
    # so plain and ensemble arms share one recipe; the evaluation loads the
    # member checkpoints without retraining (path 1 of fit_uncertainty).
    if args.strategy in ENSEMBLE_STRATEGIES:
        def train_members(lab: np.ndarray, rnd: int) -> list:
            members = []
            for m in range(args.n_members):
                cache = (args.out_root / "shared" /
                         f"{ds}_ens_round0_seed{args.seed}_n{args.init_size}_m{m}.pth")
                if rnd == 0 and cache.exists():
                    members.append(al_dcic.load_checkpoint(
                        ds, cache, expect_meta={"epochs": args.epochs}))
                    continue
                tag = (f"ens-r0-m{m}" if rnd == 0
                       else f"{args.strategy}-r{rnd}-m{m}")
                mem = al_dcic.train_plain(ds, lab, args.seed, tag, args.epochs)
                if rnd == 0:
                    # Concurrent tasks could race on this cache; the submit
                    # scripts train round 0 in a first job and start the other
                    # arms after it. The atomic write prevents partial reads.
                    al_dcic.save_checkpoint(mem, cache, {
                        "dataset": ds, "round": 0, "seed": args.seed, "member": m,
                        "n_labeled": int(len(lab)), "epochs": args.epochs,
                        "recipe": "dcic-adamw"})
                members.append(mem)
            return members

        def save_members(members: list, rnd: int) -> None:
            import yaml  # noqa: PLC0415
            paths = []
            for m, mem in enumerate(members):
                p = out / f"round{rnd}_member{m}.pth"
                al_dcic.save_checkpoint(mem, p, {
                    "dataset": ds, "strategy": args.strategy, "round": rnd,
                    "seed": args.seed, "member": m, "epochs": args.epochs})
                paths.append(str(p))
            variant = al_dcic.ensemble_dataset_variant(ds, paths)
            (out / f"round{rnd}_ensemble_dataset.yaml").write_text(
                yaml.safe_dump(variant, sort_keys=True))

        members = train_members(labeled, 0)
        save_members(members, 0)
        acc0 = al_dcic.accuracy_from_probs(
            ds, test_idx, al_dcic.member_probs(members, ds, test_idx).mean(axis=2))
        curve = [{"round": 0, "n_labeled": int(len(labeled)), "test_acc": acc0,
                  "wall_s": time.time() - t0}]
        print(f"round 0 ({args.strategy}): acc {acc0:.4f}", flush=True)
        for rnd in range(1, args.rounds + 1):
            t_r = time.time()
            samples = al_dcic.member_probs(members, ds, pool)
            score = (al_dcic.mi_from_samples(samples) if args.strategy == "ensemble_eu"
                     else al_dcic.tu_from_samples(samples))
            order = np.argsort(-score)
            acq = pool[order[:args.acq_size]]
            diag = al_dcic.acquisition_diagnostics(
                ds, acq, samples.mean(axis=2)[order[:args.acq_size]])
            labeled = np.sort(np.concatenate([labeled, acq]))
            pool = np.sort(np.setdiff1d(pool, acq, assume_unique=True))
            members = train_members(labeled, rnd)
            save_members(members, rnd)
            np.save(out / f"round{rnd}_acquired.npy", acq)
            acc = al_dcic.accuracy_from_probs(
                ds, test_idx, al_dcic.member_probs(members, ds, test_idx).mean(axis=2))
            curve.append({"round": rnd, "n_labeled": int(len(labeled)),
                          "test_acc": acc, "wall_s": time.time() - t_r,
                          "acquisition": diag})
            print(f"round {rnd} ({args.strategy}): n={len(labeled)} acc {acc:.4f} "
                  f"({time.time() - t_r:.0f}s)", flush=True)
        write_curve(out, args, curve, t0, {
            **base_extra, "n_members": args.n_members,
            "stopping_rule": "recipe early stop (patience on 10% labeled-subset "
                             "val), best-val state, all members"})
        print(f"DONE {out} total {time.time() - t0:.0f}s", flush=True)
        return 0

    # --- native arms: the fork method's own model class -------------------
    # evidential_eu/tu share the round-0 handle cached per (dataset, family,
    # seed); ddu_eu likewise. The fork's fit/extract with the DCIC
    # construction; state of the best validation loss over the full epoch
    # budget (the fork's convention), unlike the recipe arms, which stop
    # early.
    if args.strategy in NATIVE_STRATEGIES:
        family, score_key = args.strategy.rsplit("_", 1)
        mod = al_dcic.native_module(family)

        def fit_cached_round0():
            cache = (args.out_root / "shared" /
                     f"{ds}_native_{family}_round0_seed{args.seed}_n{args.init_size}.pth")
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.exists():
                h = mod.load(cache)
                if int(h.method_config.get("epochs", -1)) != int(args.epochs):
                    raise RuntimeError(
                        f"round-0 cache {cache} epochs "
                        f"{h.method_config.get('epochs')} != budget {args.epochs}")
                return h
            h = al_dcic.fit_native(ds, family, labeled, args.seed, 0, args.epochs)
            tmp = cache.with_suffix(f".tmp.{os.getpid()}")
            mod.save(h, tmp)
            os.replace(tmp, cache)
            return h

        def save_round(handle, rnd: int) -> None:
            run_dir = regret_root / f"{REGRET_TAG}_{ds}_{args.strategy}_seed{args.seed}_r{rnd}"
            al_dcic.save_native_run(family, handle, run_dir, args.seed, {
                "built_by": "bridge/al_dcic_experiment.py (native AL arm)",
                "dataset": ds, "strategy": args.strategy, "round": rnd,
                "seed": args.seed, "n_labeled": int(len(labeled)),
                "epochs": args.epochs})

        handle = fit_cached_round0()
        save_round(handle, 0)
        curve = [{"round": 0, "n_labeled": int(len(labeled)),
                  "test_acc": al_dcic.native_test_accuracy(ds, family, handle, args.seed),
                  "wall_s": time.time() - t0}]
        print(f"round 0 ({args.strategy}): acc {curve[-1]['test_acc']:.4f}", flush=True)
        for rnd in range(1, args.rounds + 1):
            t_r = time.time()
            scored = al_dcic.score_native(ds, family, handle, pool)
            order = np.argsort(-scored[score_key])
            acq = pool[order[:args.acq_size]]
            diag = al_dcic.acquisition_diagnostics(
                ds, acq, scored["mean_probs"][order[:args.acq_size]])
            labeled = np.sort(np.concatenate([labeled, acq]))
            pool = np.sort(np.setdiff1d(pool, acq, assume_unique=True))
            handle = al_dcic.fit_native(ds, family, labeled, args.seed, rnd, args.epochs)
            save_round(handle, rnd)
            np.save(out / f"round{rnd}_acquired.npy", acq)
            acc = al_dcic.native_test_accuracy(ds, family, handle, args.seed)
            curve.append({"round": rnd, "n_labeled": int(len(labeled)),
                          "test_acc": acc, "wall_s": time.time() - t_r,
                          "acquisition": diag})
            print(f"round {rnd} ({args.strategy}): n={len(labeled)} acc {acc:.4f} "
                  f"({time.time() - t_r:.0f}s)", flush=True)
        write_curve(out, args, curve, t0, {
            **base_extra,
            "stopping_rule": "fork-native best-val-loss selection over the full "
                             "epoch budget (no patience early stop; documented "
                             "asymmetry vs the recipe arms); training recipe = "
                             "method YAML + DCIC method_overrides (SGD 3e-3)"})
        print(f"DONE {out} total {time.time() - t0:.0f}s", flush=True)
        return 0

    # --- plain single-model arms ------------------------------------------
    # The round-0 model is shared by all plain strategies of one (dataset,
    # seed); the path must match the shared round-0 path in al_dcic.sbatch.
    shared = args.out_root / "shared" / f"{ds}_round0_seed{args.seed}_n{args.init_size}.pth"
    if shared.exists():
        model = al_dcic.load_checkpoint(ds, shared, expect_meta={"epochs": args.epochs})
        print(f"round 0: loaded shared model {shared.name}", flush=True)
    else:
        # Concurrent tasks could race on this cache; the submit scripts train
        # round 0 in a first job and start the other arms after it
        # (sbatch --dependency).
        print(f"round 0: training on {len(labeled)} points", flush=True)
        model = al_dcic.train_plain(ds, labeled, args.seed, "shared-r0", args.epochs)
        al_dcic.save_checkpoint(model, shared, {
            "dataset": ds, "round": 0, "seed": args.seed,
            "n_labeled": int(len(labeled)), "epochs": args.epochs,
            "recipe": "dcic-adamw"})

    curve = [{"round": 0, "n_labeled": int(len(labeled)),
              "test_acc": al_dcic.accuracy_from_probs(
                  ds, test_idx, al_dcic.forward_probs(model, ds, test_idx)),
              "wall_s": time.time() - t0}]
    print(f"round 0: acc {curve[-1]['test_acc']:.4f}", flush=True)

    for rnd in range(1, args.rounds + 1):
        t_r = time.time()
        h_pool = al_dcic.forward_probs(model, ds, pool)
        acq = acquire_plain(args.strategy, model, ds, pool, labeled, h_pool,
                            args.acq_size, args.seed, rnd)
        pos = {int(i): r for r, i in enumerate(pool)}
        diag = al_dcic.acquisition_diagnostics(
            ds, acq, h_pool[[pos[int(i)] for i in acq]])
        labeled = np.sort(np.concatenate([labeled, acq]))
        pool = np.sort(np.setdiff1d(pool, acq, assume_unique=True))
        model = al_dcic.train_plain(ds, labeled, args.seed,
                                    f"{args.strategy}-r{rnd}", args.epochs)
        al_dcic.save_checkpoint(model, out / f"round{rnd}_model.pth", {
            "dataset": ds, "strategy": args.strategy, "round": rnd,
            "seed": args.seed, "n_labeled": int(len(labeled)),
            "epochs": args.epochs})
        np.save(out / f"round{rnd}_acquired.npy", acq)
        acc = al_dcic.accuracy_from_probs(
            ds, test_idx, al_dcic.forward_probs(model, ds, test_idx))
        curve.append({"round": rnd, "n_labeled": int(len(labeled)), "test_acc": acc,
                      "wall_s": time.time() - t_r, "acquisition": diag})
        print(f"round {rnd}: n={len(labeled)} acc {acc:.4f} "
              f"({time.time() - t_r:.0f}s)", flush=True)

    write_curve(out, args, curve, t0, {
        **base_extra,
        "stopping_rule": "recipe early stop (patience on 10% labeled-subset "
                         "val), best-val state -- identical for every plain "
                         "strategy/round"})
    print(f"DONE {out} total {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
