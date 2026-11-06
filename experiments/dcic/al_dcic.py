"""Datasets, training recipe and uncertainty methods of the DCIC active-learning experiment.

Library of al_dcic_experiment.py (the driver of one trajectory). It imports the DCIC data code and the evidential
and DDU methods of the epistemic-eval fork ($EUEVAL_PROBLY_RECORD; released as the overlay
third_party/probly_epistemic_eval on upstream probly 5dd45a07) and writes nothing itself: the driver writes every
file, under --out-root and the regret run directories. The conventions follow the CIFAR-10 active-learning code
(al_experiment.py, al_native.py): dseed() seeding, atomic caches, {"state_dict": ...} checkpoint blobs, and run
directories that the fork's pipeline evaluates unchanged. AL_DCIC_ARCHIVE, AL_DCIC_REB and AL_DCIC_DATA_ROOT
override the fork checkout, the working directory ($EUEVAL_WORKDIR) and the data root.

Datasets: pig (K=4), mice_bone (K=3), dcic_synthetic (K=6), treeversity_6 (K=6), treeversity_1 (K=6), turkey (K=3),
plankton (K=10); the Benthic drivers (al_dcic_majority_benthic.py, al_dcic_soft_benthic.py) append benthic. All
share the DCIC recipe of the dataset YAMLs: torchvision ResNet-18 with ImageNet weights and a fresh K-class head,
AdamW lr 3e-4, weight decay 1e-4, batch 32, cosine schedule, 100 epochs, early stopping with patience 20 on a 10%
validation split of the labeled subset, horizontal flip, 224 px, num_workers 0, and cross-entropy against the
annotator distribution (see "Training targets" below).

Fork code used (paths relative to the root of the epistemic-eval fork, with its line numbers):

  experiments/epistemic_eval/datasets/dcic.py
    :110  pick_test_fold(seed, fold_names): sorted(set(folds))[seed % n];
          folds part1..part5 on disk, so seed s tests fold part{(s % 5) + 1}
    :153  _DeterministicDCIC: deterministic class-column order
          (labels sorted by str, :178-184) and row-stochastic vote-histogram
          targets (:186-198); wraps the upstream loader, whose
          label_mappings iteration order depends on PYTHONHASHSEED
          (src/probly/datasets/torch.py:157-161)
    :219  _build_loader(dataset_name, data_root, transform) -> _DeterministicDCIC
    :246  fold_indices / :260 split_test_train_indices(loader, seed)
          -> (test_fold, train_indices, test_indices); dataset order kept
    :298  split_train_val_indices(train_indices, seed, val_fraction):
          seeded permutation; the last val_fraction of the permuted list is
          the validation split
    :318  build_transform(train=): HFlip (train only) -> Resize(224,224) ->
          ToTensor -> Normalize(ImageNet mean/std)
    :340  _DataLoaderProvider (FeatureProvider-shaped DataLoader wrapper)
    :370  _make_provider(name, root, indices, train=, augment=, batch_size=,
          num_workers=): fresh loader per call, Subset, shuffle=train&augment,
          pin_memory=cuda; used unchanged for the providers of the native arms
    :415  build_test_provider(dataset_config, seed, batch_size, num_workers)
    :526  make_resnet18_factory(num_classes, pretrained=): torchvision
          resnet18 (IMAGENET1K_V1 when pretrained) with a fresh Linear(512, K)
    :561  _data_root_from_config / :578 _dataset_name_from_config (dcic_name)

  experiments/epistemic_eval/scripts/train_classifier.py  (source of the recipe)
    :438-475  _read_dcic_training_hparams: adamw and cosine fixed; typed reads
          of lr / weight_decay / batch_size / epochs / patience / val_fraction /
          num_workers / horizontal_flip (mirrored by recipe_hparams)
    :478-664  _train_dcic_run, the loop mirrored by train_plain:
          AdamW over the requires_grad parameters (:552-556), CosineAnnealingLR
          with T_max=epochs (:563-565), soft-label cross-entropy
          -(y * log_softmax(logits)).sum(1).mean() (:586-587, validation
          :607-608), argmax-against-argmax train and validation accuracy
          (:593, :611), snapshot at the best validation loss (:625-630),
          patience break before scheduler.step (:631-644), best-state
          fallback and save (:646-653)

  experiments/epistemic_eval/scripts/fit_uncertainty.py
    :85-109   _build_full_network_factory, DCIC branch: make_resnet18_factory(
          num_classes=classifier.num_classes, pretrained=classifier.pretrained
          (true)); replicated when the native arms are fitted
    :395-398  _load_classifier_state_dict accepts {"state_dict": ...} blobs
          (the plain and ensemble checkpoints written here use that format)
    :497      setup_determinism(seed) before fit() (the model is initialized
          inside fit() before the wrapper's own setup_determinism); replicated
    :513-517  method_config.update(training.method_overrides); for the DCIC
          datasets: epochs 100, lr 3.0e-3, momentum 0.9, nesterov false,
          weight_decay 1.0e-4 (no optimizer key, so the wrappers' 'sgd'
          default applies, methods/_base.py:230-239); replicated for the
          native evidential and DDU fits
    :551-554  ensemble with ensemble_classifier_paths: stub provider, no
          training (the replay path of the per-round ensemble members)
    :576-606  DCIC providers via build_train_val_providers with the
          num_classes guard; mirrored, restricted to labeled_idx, by
          _make_labeled_train_val_providers
    :638-639  mc_dropout replay: epochs=0 short-circuit after loading
          --classifier-state-dict-path (the DCIC plain checkpoints are loaded
          and not retrained, as in the CIFAR-10 study)
    :641-652  fit keyword contract (method_config, dataset_config,
          data_provider, model_factory, seed, val_data_provider)

  experiments/epistemic_eval/scripts/extract_uncertainties.py
    :146-177  _make_test_provider, DCIC dispatch: build_test_provider with
          seed = merged["seed"] of config.yaml (:263-264), so the config of a
          run directory must carry the root seed of the trajectory for the
          test fold to match
    :247-259  DCIC reload factory: make_resnet18_factory(pretrained=False)
          (the state_dict overwrites it); replicated for in-process scoring
    :266-269  n_samples = method_config n_samples|n_members; extract call

  experiments/epistemic_eval/scripts/prepare_dcic_p_star.py
    :62-108   build_p_star: the p* rows are loader.targets[i] of the
          transform-free _DeterministicDCIC (:84-87), checked to be
          row-stochastic (:95-103). p_star() below reads the same loader
          attribute, so the p* of the pool and the pipeline's test-fold files
          share source, class-column order and normalization. Index
          alignment: dataset index i is the first-appearance order of
          image_path in annotations.json (src/probly/datasets/torch.py:147-161,
          kept by dcic.py:186); the providers, the p* files and this module
          all derive indices from that order.

  experiments/epistemic_eval/methods/_base.py
    :35   derive_member_seed (member seeding of the fork's ensemble; replay only)
    :178  setup_determinism  :195 build_optimizer ('sgd' default :230-239)
    :246  train_with_val_tracking: restores the state of the best validation
          loss (:369-371), no early stopping (the native arms run the full
          epoch budget)

  experiments/epistemic_eval/methods/evidential_classification.py
    :54   EvidentialClassificationHandle  :184 fit  :239 save  :249 load
    :255  extract -> {"alpha" (N,K), "evidence" (N,), "indices"} in provider
          order (:284-295); training keys read at :131-181 (epochs,
          optimizer, lr, momentum, weight_decay, nesterov; cosine :170-172)
  experiments/epistemic_eval/methods/ddu.py
    :59   DDUHandle  :233 fit (sn_coeff :268)  :288 save  :293 load
    :299  extract -> {"probs" (N,K), "density" (N,) = logsumexp of the
          per-class log-densities (:340), "indices"}; phase A trainer
          :92-157 (same config keys), phase B GMM fit on the train provider
          :160-190
  experiments/epistemic_eval/methods/mc_dropout.py   (replay contract only)
    :186-187 fit wraps the network with probly dropout(p=classifier_dropout_p);
    :288-296 extract re-wraps and loads the state_dict; :225-244 train mode
          for the dropout layers only; the plain checkpoints replay through
          this path unchanged
  experiments/epistemic_eval/methods/ensemble.py     (replay contract only)
    :241  fit; :277 n_members required; :280-302 the ensemble_classifier_paths
          branch accepts {"state_dict": ...} member blobs and raises
          ValueError if n_members > len(paths), so M >= n_members (= 5)
          members are saved
  experiments/epistemic_eval/configs/methods/ensemble.yaml:19  n_members: 5
          (M=5 as in the fork's DCIC and CIFAR-10 ensemble configurations and
          the CIFAR-10 active-learning study; the M=10 of the probly tabular
          benchmark is not used, for compute cost)

  src/probly/method/dropout/torch.py:12-25 + dropout/_common.py:36-43
          dropout() inserts nn.Dropout before every non-first nn.Linear; the
          only Linear of torchvision's resnet18 is model.fc, so fc becomes
          Sequential(Dropout, Linear) and its keys fc.* become fc.1.*
  src/probly/method/dropconnect/torch.py:14-22 + layers/torch.py:649-694
          dropconnect() replaces nn.Linear with DropConnectLinear, which
          keeps the parameter names weight/bias, so the keys are unchanged;
          train mode masks the weights, eval mode rescales them by (1-p)
  src/probly/quantification/decomposition/evidential.py:12-27
          evidential convention of the paper: EU = K / alpha_0,
          TU(CE) = H(alpha/alpha_0)
  src/probly/quantification/decomposition/ddu.py:14-30
          DDU convention of the paper: EU = -log q(z), TU(CE) = H(probs) + EU

  experiments/epistemic_eval/tests/conftest.py:28  make_synthetic_dcic_fixture
          (builder of a small synthetic test fixture; not used by the experiment)

Training targets: the DCIC recipe trains on the annotator distribution. The fork's base-network loop
(train_classifier.py:586-587), the native wrappers (the digamma Bayes-risk cross-entropy of evidential on (B, K) soft
rows; -(y*log_softmax).sum(1).mean() for DDU, the ensemble and MC-Dropout) and the providers all consume the (B, K)
row-stochastic vote histograms that _DeterministicDCIC yields. train_plain does the same and never uses the argmax.
Argmax labels appear in three places only, as in the fork: the class assignment of DDU's phase-B GMM (ddu.py:185),
accuracy (argmax against argmax, train_classifier.py:593), and the Laplace fit loader here (the classification
likelihood of laplace-torch requires integer targets; the fork has no DCIC Laplace method, its laplace.py is a
linear probe for APPA-REAL, so the post hoc last-layer KRON construction of the CIFAR-10 active-learning arm is
reused).

True-quantity arms: closed forms per point under the log loss, from the annotator distribution p* of the pool (the
same source as the pipeline's p* files, see prepare_dcic_p_star above):
    oracle_eu = KL(p* || h)            E*, the realized regret of the current model
    oracle_au = H(p*)                  A*, the aleatoric component
    oracle_tu = H(p*) + KL(p* || h)    T* = CE(p*, h), the true risk of the point
The arm acquires the points with the largest score.

Seeding (dseed is identical to al_experiment.dseed: blake2b(digest_size=8) of '|'.join(parts), mod 2**31):
    pool/init      dseed("aldcic-pool", dataset, seed)         shared by all
                   strategies of one (dataset, seed)
    plain init     dseed("aldcic-init", dataset, tag, seed)    head initialization
    plain shuffle  dseed("aldcic-shuffle", dataset, tag, seed) DataLoader generator
    plain valsplit dseed("aldcic-val", dataset, tag, seed)     10% validation split
    mc dropout     dseed("aldcic-mc", dataset, strategy, seed, round)
    dropconnect    dseed("aldcic-dropconnect", dataset, seed, round)
    laplace        dseed("aldcic-laplace", dataset, seed, round)
    random acq     dseed("aldcic-acq-random", dataset, seed, round)
    native fit     dseed("aldcic-native-fit", dataset, family, seed, round)
    native split   dseed("aldcic-native-split", dataset, family, seed, round)

Dependencies: the standard library, numpy, torch, yaml, PIL (through the fork) and the fork; laplace-torch is
imported lazily (installed only for the laplace arms).
"""

from __future__ import annotations
import paths as eueval_paths  # paths of the working directory and probly checkouts (experiments/common/paths.py)

import dataclasses
import hashlib
import json
import os
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

HOME = pathlib.Path.home()
#: Checkout of the epistemic-eval fork (read only); AL_DCIC_ARCHIVE overrides
#: it and AL_DCIC_REB the working directory.
ARCHIVE = pathlib.Path(os.environ.get("AL_DCIC_ARCHIVE", str(eueval_paths.PROBLY_RECORD)))
REB = pathlib.Path(os.environ.get("AL_DCIC_REB", str(eueval_paths.WORKDIR)))
for _p in (str(ARCHIVE), str(ARCHIVE / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.epistemic_eval.datasets.dcic import (  # noqa: E402
    _build_loader,
    _DataLoaderProvider,
    _make_provider,
    build_transform,
    make_resnet18_factory,
    split_test_train_indices,
    split_train_val_indices,
)
from experiments.epistemic_eval.methods import ddu as _ddu_mod  # noqa: E402
from experiments.epistemic_eval.methods import (  # noqa: E402
    evidential_classification as _evid_mod,
)
from experiments.epistemic_eval.methods._base import setup_determinism  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#: The loader resolves images/annotations under <DATA_ROOT>/<DCICName>/.
#: The dataset YAMLs carry the root "data" relative to the fork's working
#: directory; in-process work needs an absolute root because this code does
#: not run from there. Saved run-directory configs keep the YAML's relative
#: root, so the fork's scripts replay them from the fork root.
DATA_ROOT = pathlib.Path(os.environ.get("AL_DCIC_DATA_ROOT", str(ARCHIVE / "data")))

#: dataset_key -> configs/datasets/<key>.yaml. The YAML's loader.dcic_name
#: carries the canonical loader name (Pig, MiceBone, Synthetic,
#: Treeversity#6, Treeversity#1, Turkey, Plankton: the keys of the fork's
#: DCIC_LOADERS dict, dcic.py:82-92). The names with '#' never reach a
#: shell: sbatch, the CLI and the environment carry only these snake_case
#: keys; the dcic_name stays inside the YAML and is joined to DATA_ROOT by
#: pathlib inside _build_loader (dcic.py:219 via _resolve_loader:141).
DATASETS = (
    "pig", "mice_bone", "dcic_synthetic",
    # Further datasets. Their YAMLs carry the same training block (adamw 3e-4,
    # wd 1e-4, batch 32, epochs 100, patience 20, val 0.1, cosine, hflip, and
    # the method_overrides SGD 3e-3); the per-seed oracle runs
    # 20260504_main_oracle_<key>_seed{0..4} exist for every key, which the
    # regret evaluation in al_dcic.sbatch requires.
    "treeversity_6", "treeversity_1", "turkey", "plankton",
)

_NATIVE_MODULES = {"evidential": _evid_mod, "ddu": _ddu_mod}
_METHOD_YAML = {"evidential": "evidential.yaml", "ddu": "ddu.yaml"}
_HANDLE_CLS = {
    "evidential": _evid_mod.EvidentialClassificationHandle,
    "ddu": _ddu_mod.DDUHandle,
}
# Same guard as al_native / build_handles: the run-directory format would
# break silently if the fork's handle dataclass gained or renamed fields.
_EXPECTED_HANDLE_FIELDS = {"state_dict", "head_factory_args", "method_config", "dataset_config", "seed"}


def dseed(*parts) -> int:
    """Deterministic cross-process seed; byte-identical to al_experiment.dseed."""
    b = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(b, "big") % (2**31)


# --------------------------------------------------------------------------
# dataset config / loader / fold machinery
# --------------------------------------------------------------------------
_cfg_cache: dict[str, dict] = {}
_loader_cache: dict[str, object] = {}


def load_dataset_cfg(dataset_key: str) -> dict:
    """The fork's configs/datasets/<key>.yaml, verbatim (a fresh copy)."""
    if dataset_key not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset_key!r}")
    if dataset_key not in _cfg_cache:
        _cfg_cache[dataset_key] = yaml.safe_load(
            (ARCHIVE / f"experiments/epistemic_eval/configs/datasets/{dataset_key}.yaml").read_text()
        )
    return json.loads(json.dumps(_cfg_cache[dataset_key]))  # deep copy


def dcic_name(dataset_key: str) -> str:
    """Canonical DCIC loader name from the config (loader.dcic_name)."""
    return str(load_dataset_cfg(dataset_key)["loader"]["dcic_name"])


def base_loader(dataset_key: str):
    """Transform-free _DeterministicDCIC (dcic.py:219), the source of indices, p* and folds.

    Cached per dataset; images load lazily, so this only parses
    annotations.json. Its .targets rows are exactly what
    prepare_dcic_p_star.build_p_star (:84-87) saves for the test fold.
    """
    if dataset_key not in _loader_cache:
        _loader_cache[dataset_key] = _build_loader(dcic_name(dataset_key), DATA_ROOT, transform=None)
    return _loader_cache[dataset_key]


def num_classes(dataset_key: str) -> int:
    """Loader-derived K, guarded against the YAML (fit_uncertainty.py:589-606)."""
    k = int(base_loader(dataset_key).num_classes)
    declared = int(load_dataset_cfg(dataset_key)["classifier"]["num_classes"])
    if k != declared:
        raise ValueError(
            f"{dataset_key}: classifier.num_classes={declared} disagrees with the "
            f"loader's n_classes={k} (unique labels in annotations.json)."
        )
    return k


def splits(dataset_key: str, seed: int) -> tuple[str, np.ndarray, np.ndarray]:
    """(test_fold, train_pool_idx, test_idx) via the fork's per-seed fold rotation.

    Identical to split_test_train_indices (dcic.py:260), the rotation that
    the per-seed oracle runs (*_main_oracle_<ds>_seed<N>) and the test
    provider of extract_uncertainties use, so the per-round checkpoints are
    evaluated on the matching held-out fold.
    """
    fold, train_idx, test_idx = split_test_train_indices(base_loader(dataset_key), seed)
    return fold, np.asarray(train_idx, dtype=np.int64), np.asarray(test_idx, dtype=np.int64)


def initial_pool(dataset_key: str, seed: int, init_size: int) -> tuple[np.ndarray, np.ndarray]:
    """(labeled, pool) over the non-test folds; shared by all strategies of one (dataset, seed)."""
    _, train_idx, _ = splits(dataset_key, seed)
    if init_size >= len(train_idx):
        raise ValueError(f"init_size {init_size} >= train pool {len(train_idx)}")
    rng = np.random.default_rng(dseed("aldcic-pool", dataset_key, seed))
    perm = rng.permutation(train_idx)
    return np.sort(perm[:init_size]), np.sort(perm[init_size:])


def p_star(dataset_key: str, idx: np.ndarray) -> np.ndarray:
    """(n, K) float64 annotator distributions for dataset rows ``idx``.

    Same source and normalization as the pipeline's p* files: the
    row-stochastic vote histograms of the transform-free _DeterministicDCIC
    with str-sorted class columns (prepare_dcic_p_star.py:84-87,
    dcic.py:178-198). Row i belongs to dataset index idx[i] (first-appearance
    order in annotations.json; see the module docstring for the alignment).
    """
    loader = base_loader(dataset_key)
    rows = [loader.targets[int(i)].detach().cpu().numpy() for i in np.asarray(idx)]
    out = np.stack(rows, axis=0).astype(np.float64)
    drift = float(np.max(np.abs(out.sum(axis=1) - 1.0)))
    if drift > 1e-5:  # same tolerance as prepare_dcic_p_star.py:95-103
        raise ValueError(f"p* rows deviate from 1.0 by {drift:.3e}")
    return out


def hard_labels(dataset_key: str, idx: np.ndarray) -> np.ndarray:
    """argmax of p* (int64); used only for accuracy and as the Laplace fit targets."""
    return p_star(dataset_key, idx).argmax(axis=1).astype(np.int64)


# --------------------------------------------------------------------------
# the DCIC recipe (plain arms and ensemble members)
# --------------------------------------------------------------------------
def recipe_hparams(dataset_cfg: dict) -> dict:
    """Typed recipe reads; mirrors _read_dcic_training_hparams (train_classifier.py:438-475)."""
    training = dataset_cfg["training"]
    if str(training["optimizer"]) != "adamw" or str(training.get("schedule", "cosine")) != "cosine":
        raise ValueError("DCIC recipe is locked to adamw + cosine (train_classifier.py:451-464)")
    if not bool(training.get("augmentation", {}).get("horizontal_flip", True)):
        raise ValueError("DCIC recipe expects horizontal_flip augmentation")
    return {
        "lr": float(training["lr"]),
        "weight_decay": float(training["weight_decay"]),
        "batch_size": int(training["batch_size"]),
        "epochs": int(training["epochs"]),
        "patience": int(training.get("patience", 10)),
        "val_fraction": float(training.get("val_fraction", 0.1)),
        "num_workers": int(training.get("num_workers", 0)),
    }


class _HardLabelView(torch.utils.data.Dataset):
    """Wraps a DCIC loader subset to yield (image, int argmax label).

    Used only by the Laplace fit loader: the classification likelihood of
    laplace-torch requires integer targets. All training uses the annotator
    distributions (see "Training targets" in the module docstring).
    """

    def __init__(self, base) -> None:
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        x, y = self.base[i]
        return x, int(torch.as_tensor(y).argmax())


def _subset_loader(dataset_key: str, idx: np.ndarray, *, augment: bool, shuffle: bool,
                   batch_size: int, generator: torch.Generator | None = None,
                   num_workers: int = 0, hard: bool = False) -> torch.utils.data.DataLoader:
    """DataLoader over dataset rows ``idx``; mirrors _make_provider (dcic.py:370-412).

    Fresh loader with build_transform(train=augment) (dcic.py:318-337),
    Subset, pin_memory=cuda. Unlike _make_provider, an explicit seeded
    ``generator`` may drive the shuffle (the dseed convention of the plain
    arms); the native arms use the fork's _make_provider unchanged.
    """
    ds = _build_loader(dcic_name(dataset_key), DATA_ROOT, transform=build_transform(train=augment))
    if hard:
        ds = _HardLabelView(ds)
    subset = torch.utils.data.Subset(ds, [int(i) for i in np.asarray(idx)])
    return torch.utils.data.DataLoader(
        subset, batch_size=int(batch_size), shuffle=bool(shuffle),
        num_workers=int(num_workers), pin_memory=bool(torch.cuda.is_available()),
        generator=generator,
    )


def train_plain(dataset_key: str, labeled_idx: np.ndarray, seed: int, tag: str,
                epochs: int | None = None) -> nn.Module:
    """Train a fresh ImageNet-initialized resnet18 on the labeled subset.

    The DCIC recipe, mirrored from _train_dcic_run
    (train_classifier.py:478-664) with one change: the 10% validation split
    for early stopping is taken from the labeled subset (the fork takes it
    from all non-test folds; in active learning only the labeled rows have
    labels). Soft-label cross-entropy, AdamW lr 3e-4 wd 1e-4, cosine over the
    epoch budget, early stopping on the validation loss with patience, and
    the state of the best validation loss restored. Head initialization and
    shuffle are seeded per (dataset, tag, seed).
    """
    cfg = load_dataset_cfg(dataset_key)
    hp = recipe_hparams(cfg)
    if epochs is not None:
        hp["epochs"] = int(epochs)
    k = num_classes(dataset_key)
    labeled_idx = np.sort(np.asarray(labeled_idx, dtype=np.int64))

    # 10% validation split within the labeled subset (dcic.py:298-315 semantics).
    train_rows, val_rows = split_train_val_indices(
        labeled_idx.tolist(), seed=dseed("aldcic-val", dataset_key, tag, seed),
        val_fraction=hp["val_fraction"])
    gen = torch.Generator().manual_seed(dseed("aldcic-shuffle", dataset_key, tag, seed))
    train_loader = _subset_loader(dataset_key, np.asarray(train_rows), augment=True,
                                  shuffle=True, batch_size=hp["batch_size"],
                                  generator=gen, num_workers=hp["num_workers"])
    val_loader = _subset_loader(dataset_key, np.asarray(val_rows), augment=False,
                                shuffle=False, batch_size=hp["batch_size"],
                                num_workers=hp["num_workers"])

    torch.manual_seed(dseed("aldcic-init", dataset_key, tag, seed))  # seeded head initialization
    model = make_resnet18_factory(num_classes=k, pretrained=True)().to(DEVICE)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(hp["epochs"], 1))

    best_val, best_state, stale = float("inf"), None, 0
    for ep in range(hp["epochs"]):
        model.train()
        tr_loss, n_tr = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            loss = -(y * torch.log_softmax(model(x), dim=1)).sum(dim=1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss += float(loss.detach()) * x.shape[0]
            n_tr += x.shape[0]
        model.eval()
        v_loss, n_v = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                loss = -(y * torch.log_softmax(model(x), dim=1)).sum(dim=1).mean()
                v_loss += float(loss) * x.shape[0]
                n_v += x.shape[0]
        v_loss /= max(n_v, 1)
        print(f"    [{tag}] epoch {ep + 1}/{hp['epochs']} train {tr_loss / max(n_tr, 1):.4f}"
              f" val {v_loss:.4f}", flush=True)
        if v_loss < best_val:
            best_val, stale = v_loss, 0
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= hp["patience"]:
                print(f"    [{tag}] early stop at epoch {ep + 1} (patience {hp['patience']})",
                      flush=True)
                break
        sched.step()  # after the early-stopping bookkeeping, as in train_classifier.py:641-644
    if best_state is not None:
        model.load_state_dict(best_state)
    return model.to(DEVICE).eval()


# --------------------------------------------------------------------------
# probability extraction on dataset rows
# --------------------------------------------------------------------------
@torch.no_grad()
def forward_probs(model: nn.Module, dataset_key: str, idx: np.ndarray,
                  batch_size: int = 64) -> np.ndarray:
    """(n, K) softmax probs on rows ``idx`` (eval transform, dataset order)."""
    loader = _subset_loader(dataset_key, idx, augment=False, shuffle=False,
                            batch_size=batch_size)
    model.eval()
    chunks = [F.softmax(model(x.to(DEVICE, non_blocking=True)), dim=1).cpu().numpy()
              for x, _ in loader]
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _load_into_transformed(module: nn.Module, base_sd: dict) -> None:
    """Load base resnet18 weights into a probly-transformed copy.

    dropout() rewraps fc as Sequential(Dropout, Linear), so fc.* becomes
    fc.1.*; dropconnect() keeps the parameter names. Tries the direct load,
    then maps the fc keys, then raises (as al_experiment._dropconnect_samples).
    """
    base_sd = {k: v.cpu() for k, v in base_sd.items()}
    try:
        module.load_state_dict(base_sd)
        return
    except RuntimeError:
        pass
    mod_keys = set(module.state_dict().keys())
    mapped = {}
    for k, v in base_sd.items():
        if k in mod_keys:
            mapped[k] = v
        elif k.startswith("fc.") and f"fc.1.{k.split('.', 1)[1]}" in mod_keys:
            mapped[f"fc.1.{k.split('.', 1)[1]}"] = v
        else:
            raise RuntimeError(f"cannot map key {k} into transformed module")
    module.load_state_dict(mapped)


@torch.no_grad()
def dropout_samples(model: nn.Module, dataset_key: str, idx: np.ndarray,
                    seed_key: tuple, p: float = 0.1, n_samples: int = 20,
                    batch_size: int = 64) -> np.ndarray:
    """probly dropout(p) inserted into the round model; S passes -> (n, K, S).

    The MC-Dropout construction of the pipeline's mc_dropout method on DCIC
    (probly dropout/torch.py:12-25 on the torchvision resnet18; train mode
    for the dropout layers only, as in mc_dropout.py:225-244).
    """
    from probly.method.dropout import dropout  # noqa: PLC0415

    k = num_classes(dataset_key)
    dm = dropout(make_resnet18_factory(num_classes=k, pretrained=False)(), p=p)
    _load_into_transformed(dm, model.state_dict())
    dm.to(DEVICE).eval()
    drop_types = (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d,
                  nn.AlphaDropout, nn.FeatureAlphaDropout)
    for mod in dm.modules():
        if isinstance(mod, drop_types):
            mod.train()
    loader = _subset_loader(dataset_key, idx, augment=False, shuffle=False,
                            batch_size=batch_size)
    out = np.zeros((len(idx), k, n_samples), dtype=np.float32)
    torch.manual_seed(dseed("aldcic-mc", *seed_key))
    for s in range(n_samples):
        off = 0
        for x, _ in loader:
            pr = F.softmax(dm(x.to(DEVICE, non_blocking=True)), dim=1)
            out[off:off + pr.shape[0], :, s] = pr.cpu().numpy()
            off += pr.shape[0]
    return out


@torch.no_grad()
def dropconnect_samples(model: nn.Module, dataset_key: str, idx: np.ndarray,
                        seed: int, rnd: int, p: float = 0.1, n_samples: int = 20,
                        batch_size: int = 64) -> np.ndarray:
    """probly dropconnect(p) inserted into the round model; S stochastic passes -> (n, K, S).

    fc becomes DropConnectLinear (probly layers/torch.py:649-694, parameter
    names unchanged); the dropconnect modules are in train mode, everything
    else in eval mode.
    """
    from probly.method.dropconnect import dropconnect  # noqa: PLC0415

    k = num_classes(dataset_key)
    dc = dropconnect(make_resnet18_factory(num_classes=k, pretrained=False)(), p=p)
    _load_into_transformed(dc, model.state_dict())
    dc.to(DEVICE).eval()
    for mod in dc.modules():
        if type(mod).__name__.lower().startswith("dropconnect"):
            mod.train()
    loader = _subset_loader(dataset_key, idx, augment=False, shuffle=False,
                            batch_size=batch_size)
    out = np.zeros((len(idx), k, n_samples), dtype=np.float32)
    torch.manual_seed(dseed("aldcic-dropconnect", dataset_key, seed, rnd))
    for s in range(n_samples):
        off = 0
        for x, _ in loader:
            pr = F.softmax(dc(x.to(DEVICE, non_blocking=True)), dim=1)
            out[off:off + pr.shape[0], :, s] = pr.cpu().numpy()
            off += pr.shape[0]
    return out


def laplace_samples(model: nn.Module, dataset_key: str, labeled_idx: np.ndarray,
                    pool_idx: np.ndarray, seed: int, rnd: int,
                    n_samples: int = 20) -> np.ndarray:
    """Post hoc last-layer KRON Laplace on the round model; GLM predictive samples (n, K, S).

    laplace-torch 0.2.2.2 (the version al_dcic.sbatch installs). Fitted on the
    labeled subset with argmax targets (the classification likelihood of
    laplace-torch needs integers; the fork has no DCIC Laplace method, and
    the construction is that of the CIFAR-10 active-learning arm). The prior
    precision is optimized by marginal likelihood. The last layer is
    model.fc, a plain Linear in the round models.
    """
    from laplace import Laplace  # noqa: PLC0415  (installed only for the laplace arms)

    lab_loader = _subset_loader(dataset_key, np.sort(np.asarray(labeled_idx)),
                                augment=False, shuffle=False, batch_size=64, hard=True)
    la = Laplace(model, "classification",
                 subset_of_weights="last_layer", hessian_structure="kron")
    la.fit(lab_loader)
    la.optimize_prior_precision(method="marglik")
    pool_loader = _subset_loader(dataset_key, pool_idx, augment=False, shuffle=False,
                                 batch_size=128)
    torch.manual_seed(dseed("aldcic-laplace", dataset_key, seed, rnd))
    chunks = []
    with torch.no_grad():
        for x, _ in pool_loader:
            s = la.predictive_samples(x.to(DEVICE, non_blocking=True),
                                      pred_type="glm", n_samples=n_samples)
            chunks.append(s.permute(1, 2, 0).detach().cpu().numpy())  # (B, K, S)
    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.no_grad()
def member_probs(members: list, dataset_key: str, idx: np.ndarray) -> np.ndarray:
    """Stacked member softmax probabilities -> (n, K, M)."""
    out = np.zeros((len(idx), num_classes(dataset_key), len(members)), dtype=np.float32)
    for m, mem in enumerate(members):
        out[:, :, m] = forward_probs(mem, dataset_key, idx)
    return out


# --------------------------------------------------------------------------
# scores
# --------------------------------------------------------------------------
def entropy(p: np.ndarray) -> np.ndarray:
    """Row-wise Shannon entropy (nats) of (n, K) probabilities."""
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)


def mi_from_samples(samples: np.ndarray) -> np.ndarray:
    """EU: mutual information H(mean) - mean(H) over (n, K, S) prob samples."""
    mean = samples.mean(axis=2)
    h_each = -(samples * np.log(np.clip(samples, 1e-12, None))).sum(axis=1).mean(axis=1)
    return entropy(mean) - h_each


def tu_from_samples(samples: np.ndarray) -> np.ndarray:
    """TU: entropy of the mean prediction over (n, K, S)."""
    return entropy(samples.mean(axis=2))


def oracle_scores(dataset_key: str, pool_idx: np.ndarray, model_probs: np.ndarray) -> dict:
    """Closed-form true quantities under the log loss from the annotator distribution p* of the pool.

    eu = KL(p*||h) (E*), au = H(p*) (A*), tu = CE(p*, h) = au + eu (T*).
    ``model_probs`` is the (n, K) predictive mean of the current round model,
    aligned with pool_idx; p* comes from the same source as in the pipeline
    (see p_star)."""
    ps = p_star(dataset_key, pool_idx)                       # (n, K) float64
    h = np.clip(model_probs.astype(np.float64), 1e-12, None)
    plogp = np.where(ps > 0, ps * np.log(np.clip(ps, 1e-300, None)), 0.0)
    au = -plogp.sum(axis=1)                                  # H(p*)
    ce = -(ps * np.log(h)).sum(axis=1)                       # CE(p*, h)
    eu = ce - au                                             # KL(p*||h) >= 0
    return {"eu": eu, "au": au, "tu": ce}


def acquisition_diagnostics(dataset_key: str, acq_idx: np.ndarray,
                            model_probs_acq: np.ndarray) -> dict:
    """Statistics of the true quantities on an acquired batch (recorded in curve.json).

    H(p*) measures how aleatoric the batch is; KL(p*||h) is the realized
    per-point regret of the current round model on the acquired points."""
    o = oracle_scores(dataset_key, acq_idx, model_probs_acq)
    return {
        "n_acquired": int(len(acq_idx)),
        "h_pstar_mean": float(np.mean(o["au"])),
        "h_pstar_median": float(np.median(o["au"])),
        "kl_pstar_model_mean": float(np.mean(o["eu"])),
        "kl_pstar_model_median": float(np.median(o["eu"])),
        "ce_pstar_model_mean": float(np.mean(o["tu"])),
    }


def accuracy_from_probs(dataset_key: str, idx: np.ndarray, probs: np.ndarray) -> float:
    """Accuracy of argmax(h) against argmax(p*) (the convention of train_classifier.py:593, :611)."""
    return float((probs.argmax(axis=1) == hard_labels(dataset_key, idx)).mean())


# --------------------------------------------------------------------------
# native arms (the fork's evidential and DDU methods, DCIC construction)
# --------------------------------------------------------------------------
def load_method_cfg(family: str, dataset_cfg: dict, epochs: int | None = None) -> dict:
    """The fork's method YAML updated with the dataset's training.method_overrides.

    As in fit_uncertainty.py:513-517: the DCIC overrides (epochs 100,
    lr 3e-3, momentum 0.9, nesterov false, weight_decay 1e-4; no optimizer
    key, so the wrappers' 'sgd' default applies) update the method config.
    ``epochs`` (the epoch budget of the active-learning run) is applied on
    top; the default budget equals the overrides' 100.
    """
    if family not in _NATIVE_MODULES:
        raise ValueError(f"family must be one of {sorted(_NATIVE_MODULES)}, got {family!r}")
    cfg = yaml.safe_load(
        (ARCHIVE / f"experiments/epistemic_eval/configs/methods/{_METHOD_YAML[family]}").read_text()
    )
    overrides = (dataset_cfg.get("training", {}).get("method_overrides", {}) or {})
    cfg.update(dict(overrides))
    if epochs is not None:
        cfg["epochs"] = int(epochs)
    return cfg


def _make_labeled_train_val_providers(dataset_key: str, dataset_cfg: dict,
                                      labeled_idx: np.ndarray, split_seed: int):
    """(train, val) fork providers over the labeled subset only.

    Mirrors the DCIC branch of fit_uncertainty (:576-588): the same
    split_train_val_indices split and the fork's _make_provider
    (dcic.py:370-412: build_transform, Subset, shuffle=train&augment,
    pin_memory), except that the split runs over ``labeled_idx`` instead of
    all non-test rows and the data root is absolute (the YAML's is relative
    to the fork root). The shuffle is seeded by setup_determinism before
    fit, as in the fork (fit_uncertainty.py:497).
    """
    training = dataset_cfg.get("training", {}) or {}
    batch_size = int(training.get("batch_size", 32))
    num_workers = int(training.get("num_workers", 0))
    val_fraction = float(training.get("val_fraction", 0.1))
    labeled_idx = np.sort(np.asarray(labeled_idx, dtype=np.int64))
    train_rows, val_rows = split_train_val_indices(
        labeled_idx.tolist(), seed=split_seed, val_fraction=val_fraction)
    name = dcic_name(dataset_key)
    train_p = _make_provider(name, DATA_ROOT, [int(i) for i in train_rows],
                             train=True, augment=True,
                             batch_size=batch_size, num_workers=num_workers)
    val_p = _make_provider(name, DATA_ROOT, [int(i) for i in val_rows],
                           train=False, augment=False,
                           batch_size=batch_size, num_workers=num_workers)
    declared = int(dataset_cfg.get("classifier", {}).get("num_classes", 0))
    if int(train_p.n_classes) != declared:  # fit_uncertainty.py:589-606 guard
        raise ValueError(
            f"{dataset_key}: classifier.num_classes={declared} != loader "
            f"n_classes={train_p.n_classes}")
    return train_p, val_p


def _make_eval_provider(dataset_key: str, idx: np.ndarray, batch_size: int = 32):
    """Test-style fork provider over rows ``idx`` (no augmentation, no shuffle).

    The _make_provider construction of the DCIC test provider of
    extract_uncertainties (build_test_provider, dcic.py:415-452), with
    explicit indices; batch_size defaults to the recipe's 32 as there
    (:171-177).
    """
    return _make_provider(dcic_name(dataset_key), DATA_ROOT,
                          [int(i) for i in np.asarray(idx)],
                          train=False, augment=False,
                          batch_size=int(batch_size), num_workers=0)


def native_module(family: str):
    """The fork method module for ``family`` ('evidential' | 'ddu')."""
    if family not in _NATIVE_MODULES:
        raise ValueError(f"family must be one of {sorted(_NATIVE_MODULES)}, got {family!r}")
    return _NATIVE_MODULES[family]


def fit_native(dataset_key: str, family: str, labeled_idx: np.ndarray,
               seed: int, rnd: int, epochs: int | None = None):
    """Train the fork method on the labeled subset with the DCIC construction.

    The fork's own fit() (evidential_classification.py:184 / ddu.py:233)
    with the fork's dataset YAML (verbatim, with the relative root kept in
    the handle so that saved run directories replay from the fork root), the
    method YAML with the DCIC method_overrides (fit_uncertainty.py:513-517),
    fork providers split 90/10 within the labeled subset, and the DCIC
    make_resnet18_factory with pretrained as in the YAML
    (fit_uncertainty.py:99-109). The state of the best validation loss is
    kept by train_with_val_tracking; no early stopping (the fork's
    convention for these methods).
    """
    module = native_module(family)
    dataset_cfg = load_dataset_cfg(dataset_key)
    method_cfg = load_method_cfg(family, dataset_cfg, epochs)
    fit_seed = dseed("aldcic-native-fit", dataset_key, family, seed, rnd)
    split_seed = dseed("aldcic-native-split", dataset_key, family, seed, rnd)
    train_p, val_p = _make_labeled_train_val_providers(
        dataset_key, dataset_cfg, labeled_idx, split_seed)
    classifier_cfg = dataset_cfg.get("classifier", {})
    factory = make_resnet18_factory(
        num_classes=int(classifier_cfg.get("num_classes", 0)),
        pretrained=bool(classifier_cfg.get("pretrained", True)))
    # fit_uncertainty.py:497 seeds before fit(): model_factory() runs inside
    # fit() before the wrapper's own setup_determinism call.
    setup_determinism(fit_seed)
    return module.fit(
        method_config=method_cfg,
        dataset_config=dataset_cfg,
        data_provider=train_p,
        model_factory=factory,
        seed=fit_seed,
        val_data_provider=val_p,
    )


def score_native(dataset_key: str, family: str, handle, pool_idx: np.ndarray) -> dict:
    """Native uncertainty on pool rows: {"eu", "tu", "mean_probs"}.

    extract() over a test-style provider on ``pool_idx``; the conventions
    of the fork's decomposition modules (as in the CIFAR-10 study):
      evidential (decomposition/evidential.py:12-27):
        eu = K / alpha_0, tu = H(alpha/alpha_0), mean = alpha/alpha_0
      ddu (decomposition/ddu.py:14-30):
        eu = -log q(z), tu = H(probs) + eu, mean = probs
    Rows align with pool_idx (provider iteration order; checked).
    The reload factory uses pretrained=False (extract_uncertainties.py:247-259).
    """
    module = native_module(family)
    pool_idx = np.asarray(pool_idx, dtype=np.int64)
    provider = _make_eval_provider(dataset_key, pool_idx)
    factory = make_resnet18_factory(num_classes=num_classes(dataset_key), pretrained=False)
    out = module.extract(handle, provider, n_samples=1, model_factory=factory)
    if not np.array_equal(out["indices"], pool_idx):
        raise RuntimeError("extract() row order does not match pool_idx")
    if family == "evidential":
        alpha = out["alpha"].astype(np.float64)
        alpha0 = alpha.sum(axis=1)
        mean = alpha / alpha0[:, None]
        eu = alpha.shape[1] / alpha0
        tu = entropy(mean)
    else:
        mean = out["probs"].astype(np.float64)
        eu = -out["density"].astype(np.float64)
        tu = entropy(mean) + eu
    return {"eu": eu, "tu": tu, "mean_probs": mean}


def native_test_accuracy(dataset_key: str, family: str, handle, seed: int) -> float:
    """Predictive-mean argmax accuracy on the seed's test fold."""
    _, _, test_idx = splits(dataset_key, seed)
    return accuracy_from_probs(
        dataset_key, test_idx,
        score_native(dataset_key, family, handle, test_idx)["mean_probs"])


def save_native_run(family: str, handle, run_dir, seed: int, provenance: dict) -> None:
    """Write method.pth, config.yaml and meta.json in the layout the fork's pipeline reads.

    Same layout as al_native.save_native_run / build_handles: module.save ->
    method.pth; config.yaml = {"dataset": handle.dataset_config (verbatim
    YAML with the relative loader_kwargs.root, so that extract_uncertainties,
    compute_decomposition and compute_metrics --run work from the fork
    root), "method": handle.method_config, "seed": root seed}. The seed
    field selects the test fold in extract_uncertainties (:263-264), so it
    must be the root seed of the trajectory, never the per-round fit seed.
    """
    module = native_module(family)
    handle_cls = _HANDLE_CLS[family]
    fields = {f.name for f in dataclasses.fields(handle_cls)}
    if fields != _EXPECTED_HANDLE_FIELDS:
        raise RuntimeError(
            f"{handle_cls.__name__} fields {fields} != expected {_EXPECTED_HANDLE_FIELDS}")
    if not isinstance(handle, handle_cls):
        raise TypeError(f"handle is {type(handle).__name__}, expected {handle_cls.__name__}")
    run_dir = pathlib.Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    module.save(handle, run_dir / "method.pth")
    merged = {
        "dataset": dict(handle.dataset_config),
        "method": dict(handle.method_config),
        "seed": int(seed),
    }
    (run_dir / "config.yaml").write_text(yaml.safe_dump(merged, sort_keys=True))
    (run_dir / "meta.json").write_text(json.dumps(dict(provenance), indent=1, default=str))


# --------------------------------------------------------------------------
# persistence helpers (atomic caches, checkpoint blobs, ensemble variants)
# --------------------------------------------------------------------------
def atomic_torch_save(obj, path: pathlib.Path) -> None:
    """tmp + os.replace so concurrent readers never see partial writes."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(model: nn.Module, path: pathlib.Path, al_meta: dict) -> None:
    """Save a {"state_dict": ..., "al": ...} blob, the format that both
    _load_classifier_state_dict of fit_uncertainty (:395-398) and the path
    loader of the fork's ensemble (:295-302) accept."""
    atomic_torch_save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                       "al": dict(al_meta)}, path)


def load_checkpoint(dataset_key: str, path: pathlib.Path,
                    expect_meta: dict | None = None) -> nn.Module:
    """Reload a plain checkpoint into a fresh (non-pretrained) resnet18."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if expect_meta:
        got = blob.get("al", {})
        for kk, vv in expect_meta.items():
            if got.get(kk) != vv:
                raise RuntimeError(
                    f"cache {path} metadata mismatch: {kk}={got.get(kk)!r} != {vv!r}")
    model = make_resnet18_factory(num_classes=num_classes(dataset_key), pretrained=False)()
    model.load_state_dict(blob["state_dict"])
    return model.to(DEVICE).eval()


def ensemble_dataset_variant(dataset_key: str, member_paths: list[str]) -> dict:
    """Verbatim dataset YAML with ensemble_classifier_paths (absolute member paths).

    Read by path 1 of fit_uncertainty (:551-554): ensemble.fit loads the
    blobs without training; n_members: 5 of ensemble.yaml must not exceed
    len(member_paths) (ensemble.py:287-293)."""
    variant = load_dataset_cfg(dataset_key)
    variant["ensemble_classifier_paths"] = [str(p) for p in member_paths]
    return variant


__all__ = [
    "ARCHIVE", "DATA_ROOT", "DATASETS", "DEVICE", "REB",
    "accuracy_from_probs", "acquisition_diagnostics", "atomic_torch_save",
    "base_loader", "dcic_name", "dropconnect_samples", "dropout_samples",
    "dseed", "ensemble_dataset_variant", "entropy", "fit_native",
    "forward_probs", "hard_labels", "initial_pool", "laplace_samples",
    "load_checkpoint", "load_dataset_cfg", "load_method_cfg", "member_probs",
    "mi_from_samples", "native_module", "native_test_accuracy", "num_classes",
    "oracle_scores", "p_star", "recipe_hparams", "save_checkpoint",
    "save_native_run", "score_native", "splits", "train_plain",
    "tu_from_samples",
]
