"""DCIC active learning with SWAG on upstream probly 9b35ae48: a wrapper of dcic_al_bench.py.

The loop of dcic_al_bench.py runs unchanged (500 initial labels plus 500 per round for 8 rounds, the same pools,
seeds, ties and round-0 sharing as every native arm); for the label 'swag' this wrapper supplies the learner of the
static SWAG runs (dcic_bench_up.fit_swag, with the settings chosen on validation data by dcic_swag_select.py): the
base classifier with the recipe of the native methods (early stopping on the 10% split of the labeled rows), then 40
epochs of SGD at the constant lr 1e-2
(momentum 0.9, wd 1e-4, batch 32) with one collect_swag per epoch end (upstream probly.method.swag, max_rank 20,
scale 0.5); prediction with 30 posterior draws, each with BatchNorm re-estimated on the labeled training rows. The
draws of a model are computed once and reused for its test and pool predictions. Arms swag_eu / swag_tu; round-0
models are cached as SWAG state. Default outputs $EUEVAL_WORKDIR/al_dcic_swag/{prod,regret}, regret tag
20261021_aldcicsw.
    PYTHONPATH=$EUEVAL_PROBLY_UPSTREAM/src \
      $EUEVAL_PROBLY_UPSTREAM/.venv/bin/python dcic_al_bench_swag.py --arm swag_eu \
      --dataset pig --seed 1

--al-labels majority (default) trains every round's learner on one label per image; --al-labels soft trains it on the
annotator distributions of the labeled images (dcic_bench.fit_rows with train_labels="soft", the protocol of the
static annotator-distribution runs), so an acquired image reveals its annotator distribution. Benthic is added
in-process; it runs with the budget 250 + 8 x 250 (--init-size/--acq-size).
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import argparse  # noqa: E402

_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--al-labels", default="majority", choices=("majority", "soft"))
P, _rest = _pre.parse_known_args()
sys.argv = [sys.argv[0], *_rest]
import dcic_bench_up as UP  # noqa: E402  (registers al_bench.METHODS["swag"])
from dcic_bench_up import DB, DEVICE, al_bench, bench_train, bench_utils, dseed  # noqa: E402
import dcic_al_bench as AL  # noqa: E402

from probly.method.swag import collect_swag, swag  # noqa: E402

REB = AL.REB

def install_al_options(AL, P) -> None:
    """Benthic in the dataset list; annotator-distribution training of every round's learner when P.al_labels == 'soft'."""
    if "benthic" not in AL.AL_DATASETS:
        AL.AL_DATASETS = (*AL.AL_DATASETS, "benthic")
    if P.al_labels == "soft":
        def train_on(label, key, seed, labeled, epochs, workers, tag):
            rows_tr, rows_va = AL.db.train_val_split(labeled, AL.dseed("dcic-al-val", key, label, seed, tag))
            return AL.db.fit_rows(label, key, seed, rows_tr, rows_va, epochs, workers, tag=tag, train_labels="soft")
        AL.train_on = train_on


def mark_label_mode(curve_dir: pathlib.Path, P) -> None:
    f = curve_dir / "curve.json"
    if P.al_labels == "soft" and f.exists():
        c = json.loads(f.read_text())
        c["label_mode"] = "soft"
        c["learner"] = c.get("learner", "").replace("hard labels", "annotator distributions (soft labels)")
        f.write_text(json.dumps(c, indent=1))

SWAG_LR, SWAG_EPOCHS, SWAG_SAMPLES, MAX_RANK, SCALE = 1e-2, 40, 30, 20, 0.5
DEFAULTS = {"--out-root": str(REB / "al_dcic_swag/prod"), "--regret-root": str(REB / "al_dcic_swag/regret"),
            "--regret-tag": "20261021_aldcicsw"}
SMOKE = "--smoke" in sys.argv


class SwagLearner:
    """A SWAG posterior with the labeled training rows its BatchNorm statistics are re-estimated on."""

    def __init__(self, sw, key: str, seed: int, train_rows, workers: int):
        self.sw, self.key, self.seed, self.train_rows, self.workers = sw, key, seed, np.asarray(train_rows), workers
        self.states = None

    def draws(self) -> list:
        if self.states is None:
            n = 3 if SMOKE else SWAG_SAMPLES
            states = []
            for s in range(n):
                torch.manual_seed(dseed("dcic-al-swag-sample", self.key, self.seed, s))
                self.sw.sample_parameters()
                bn = DB.make_loader(self.key, self.train_rows, train=True, batch_size=64, workers=self.workers,
                                    seed=dseed("dcic-al-swag-bn", self.key, self.seed, s))
                torch.optim.swa_utils.update_bn(bn, self.sw.model, device=DEVICE)
                states.append({k: v.detach().clone() for k, v in self.sw.model.state_dict().items()})
            self.states = states
        return self.states


def fit_rows(label, key, seed, train_rows, val_rows, epochs, workers, tag, train_labels="majority"):
    if label != "swag":
        return _fit_rows(label, key, seed, train_rows, val_rows, epochs, workers, tag, train_labels=train_labels)
    K = DB._parse_annotations(key)[3]
    DB.patch_benchmark(key, K)
    soft = train_labels == "soft"
    cfg = DB.make_cfg("swag", key, seed, epochs, workers, train_labels=train_labels)
    if soft:
        import dcic_soft_labels  # noqa: PLC0415  (as in dcic_bench_up.fit_swag)
        dcic_soft_labels.install(bench_train, UP.bench_tf, UP.bench_builders, class_counts=None)
    train_rows, val_rows = np.asarray(train_rows, dtype=np.int64), np.asarray(val_rows, dtype=np.int64)
    train_loader = DB.make_loader(key, train_rows, train=True, batch_size=32, workers=workers,
                                  seed=dseed("dcic-bench-shuffle", key, seed, f"swag-{tag}"), soft_targets=soft)
    val_loader = DB.make_loader(key, val_rows, train=False, batch_size=64, workers=workers, soft_targets=soft)
    bench_utils.set_seed(dseed("dcic-bench-fit", "swag", key, seed, tag))
    base = DB._get_base_model("tv_resnet18", K).to(DEVICE)
    run = DB.wandb.init(mode="disabled", project="dcic_al_swag")
    t0 = time.time()
    bench_train._training_loop(base, train_loader, val_loader, cfg, DEVICE, run, bench_train._build_train_kwargs(cfg),
                               train_fn=DB.train_epoch_cross_entropy, val_fn=DB.validate_cross_entropy)
    run.finish()
    sw = swag(base, max_rank=MAX_RANK, scale=SCALE).to(DEVICE)  # deep copy of the trained base
    opt = torch.optim.SGD(sw.model.parameters(), lr=SWAG_LR, momentum=0.9, weight_decay=1e-4)
    loader = DB.make_loader(key, train_rows, train=True, batch_size=32, workers=workers,
                            seed=dseed("dcic-al-swag-shuffle", key, seed, tag), soft_targets=soft)
    n_epochs = 2 if SMOKE else SWAG_EPOCHS
    for epoch in range(n_epochs):
        sw.model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            loss = F.cross_entropy(sw.model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach())
        if not np.isfinite(total):
            raise RuntimeError(f"SWAG phase diverged at epoch {epoch + 1} ({key} s{seed} {tag})")
        collect_swag(sw)
    print(f"    [swag {key} s{seed} {tag} {train_labels}] n={len(train_rows)} base + {n_epochs} SWAG epochs, collected "
          f"{int(sw.num_collected)} ({time.time() - t0:.0f}s)", flush=True)
    info = {"n_train": int(len(train_rows)), "n_val": int(len(val_rows)), "K": K, "train_wall_s": time.time() - t0}
    learner = SwagLearner(sw, key, seed, train_rows, workers)
    if SMOKE and tag == "r0":  # --smoke writes no round-0 cache; test the save and reload on a scratch file
        save_ckpt(learner, cfg, pathlib.Path(sys.argv[sys.argv.index("--out-root") + 1]) / "smoke_r0_swag.pt",
                  {"smoke": True})
    return learner, cfg, info


@torch.no_grad()
def predict_rows(label, model, key, idx, K, seed, tag, workers):
    if label != "swag":
        return _predict_rows(label, model, key, idx, K, seed, tag, workers)
    states = model.draws()
    model.sw.model.eval()
    chunks = []
    for x, _ in DB.make_loader(key, idx, train=False, batch_size=128, workers=workers):
        x = x.to(DEVICE, non_blocking=True)
        chunks.append(np.stack([F.log_softmax(torch.func.functional_call(model.sw.model, st, (x,)).float(), dim=1)
                                .cpu().numpy() for st in states], axis=2))
    return {"logits": np.concatenate(chunks, axis=0).astype(np.float32)}


def save_ckpt(model, cfg, path, meta):
    if not isinstance(model, SwagLearner):
        return _save_ckpt(model, cfg, path, meta)
    torch.save({"swag_state": model.sw.state_dict(), "config": OmegaConf.to_container(cfg, resolve=True),
                "train_rows": model.train_rows, "key": model.key, "seed": model.seed, "meta": meta}, path)
    roundtrip_check(model, path)


def roundtrip_check(model, path) -> None:
    """The cached SWAG state reloads into an identical posterior (every tensor of the state dict equal)."""
    again, _ = load_ckpt(path)
    a, b = model.sw.state_dict(), again.sw.state_dict()
    bad = [k for k in a if k not in b or not torch.equal(a[k].cpu(), b[k].cpu())]
    if bad or set(a) != set(b):
        raise RuntimeError(f"SWAG checkpoint round trip differs: {bad[:5]} / keys {len(a)} vs {len(b)}")
    print(f"    [swag] checkpoint round trip OK ({len(a)} tensors, {path.name})", flush=True)


def load_ckpt(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if "swag_state" not in blob:
        return _load_ckpt(path)
    key = blob["key"]
    K = DB._parse_annotations(key)[3]
    DB.patch_benchmark(key, K)
    sw = swag(DB._get_base_model("tv_resnet18", K), max_rank=MAX_RANK, scale=SCALE)
    sw.load_state_dict(blob["swag_state"])
    sw.to(DEVICE)
    workers = int(sys.argv[sys.argv.index("--num-workers") + 1]) if "--num-workers" in sys.argv else 8
    return SwagLearner(sw, key, blob["seed"], blob["train_rows"], workers), OmegaConf.create(blob["config"])


def method_cfg_for_fork(label, payload):
    return UP.fork_method_cfg(label, payload) if label == "swag" else _method_cfg_for_fork(label, payload)


_fit_rows, _predict_rows = DB.fit_rows, DB.predict_rows
_save_ckpt, _load_ckpt, _method_cfg_for_fork = al_bench.save_ckpt, al_bench.load_ckpt, al_bench.method_cfg_for_fork


def main() -> int:
    UP.assert_upstream()
    DB.fit_rows, DB.predict_rows = fit_rows, predict_rows
    al_bench.save_ckpt, al_bench.load_ckpt, al_bench.method_cfg_for_fork = save_ckpt, load_ckpt, method_cfg_for_fork
    install_al_options(AL, P)
    argv = sys.argv[1:]
    for k, v in DEFAULTS.items():
        if k not in argv:
            argv += [k, v]
    sys.argv = [sys.argv[0], *argv]
    rc = AL.main()
    get = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d  # noqa: E731
    out = (pathlib.Path(get("--out-root")) / f"{get('--dataset')}_{get('--arm')}_seed{get('--seed')}_n"
           f"{get('--init-size', 500)}+{get('--acq-size', 500)}x{get('--rounds', 8)}")
    mark_label_mode(out, P)
    if out.exists():
        (out / "probly_provenance.json").write_text(json.dumps(
            {"probly_repo": UP.PROBLY_REPO, "probly_commit": UP.PROBLY_COMMIT, "probly_src": str(pathlib.Path(UP.probly.__file__).parent),
             "runner": "bridge/dcic_al_bench_swag.py -> bridge/dcic_al_bench.py", "regret_tag": get("--regret-tag"),
             "al_labels": P.al_labels,
             "learner": f"SWAG (upstream probly.method.swag, max_rank {MAX_RANK}, scale {SCALE}): native recipe base, "
                        f"{SWAG_EPOCHS} epochs SGD lr {SWAG_LR} momentum 0.9 wd 1e-4, one collect per epoch, "
                        f"{SWAG_SAMPLES} draws with BatchNorm re-estimated on the labelled training rows"},
            indent=1))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
