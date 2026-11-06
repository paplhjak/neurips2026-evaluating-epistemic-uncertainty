"""Native active-learning arms for the fork's evidential and DDU methods.

Each AL round, the fork method's OWN ``fit()`` trains on the current
labeled subset and its OWN ``extract()`` scores the unlabeled pool with
the method's native uncertainty. Imports the fork-of-record read-only;
writes only into caller-provided run dirs.

Wiring table: every API of the fork-of-record used here (paths relative
to the root of the checkout; line numbers at commit 3abe49c4):

  experiments/epistemic_eval/scripts/fit_uncertainty.py
    :165  _OneHotCIFAR10(base, num_classes)          -- int label -> (K,) one-hot float
    :190  _DataLoaderProvider(dataloader=, n_classes=, indices=, mode=, feature_dim=)
          FeatureProvider-shaped DataLoader wrapper (live per-epoch aug/shuffle)
    :240  _make_full_network_cifar10h_train_val_providers -- the construction
          mirrored (restricted to labeled_idx) by _make_labeled_train_val_providers:
          :264-281 transforms from dataset_config["training"] (random_crop
          size/padding, horizontal_flip, ToTensor, Normalize(mean, std); val =
          normalize only), :291-298 rng=np.random.default_rng(seed) permutation,
          val = first max(1, int(val_fraction*n)) rows, :301-314 DataLoader
          batch_size (training.batch_size, default 128), train shuffle=True /
          val shuffle=False, num_workers=0, pin_memory=cuda-available
    :85   _build_full_network_factory(dataset_config) -- resolves
          classifier.architecture = probly_benchmark.resnet.ResNet18 (kuangliu
          CIFAR ResNet18, src/probly_benchmark/resnet.py:144) with the
          num_classes-kwarg try/except fallback (:116-124); reused directly
    :497  setup_determinism(seed) called BEFORE fit() (model init inside fit()
          precedes the wrapper's own setup_determinism call) -- replicated
    :641-652  fit kwargs contract: method_config, dataset_config,
          data_provider, model_factory, seed, val_data_provider

  experiments/epistemic_eval/methods/_base.py
    :178  setup_determinism(seed)  (torch.manual_seed + cuda seed + det-algs)
    :195  build_optimizer          (reads optimizer/lr/momentum/weight_decay/nesterov)
    :246  train_with_val_tracking  -- best-val-loss state restored on exit (:369-371)

  experiments/epistemic_eval/methods/evidential_classification.py
    :184  fit(method_config, dataset_config, data_provider, model_factory,
          seed, *, val_data_provider) -> EvidentialClassificationHandle (:54)
          config keys read (:159-168 via _train_evidential_model):
          epochs, optimizer, lr, momentum, weight_decay, nesterov
          (+ head_factory_args at :229, None here); CosineAnnealingLR locked
    :239  save(handle, path)
    :255  extract(handle, provider, n_samples, *, model_factory) ->
          {"alpha": (N, K) float32, "evidence": (N,), "indices": (N,) int64}
          rows follow provider iteration order (:288-295)

  experiments/epistemic_eval/methods/ddu.py
    :233  fit(...) -> DDUHandle (:59); config keys read: sn_coeff (:268,
          default 3.0) + epochs, optimizer, lr, momentum, weight_decay,
          nesterov (:124-134 via _train_ddu_classifier); Phase B
          _fit_density_head (:160) walks the SAME (augmented, shuffled)
          train provider once, argmaxes one-hot labels, GMM sanitized (:192)
    :288  save(handle, path)
    :299  extract(...) -> {"probs": (N, K) float32 softmax(logits),
          "density": (N,) float32 logsumexp over per-class log densities
          (:340), "indices": (N,) int64}

  experiments/epistemic_eval/scripts/extract_uncertainties.py
    :94   _make_full_network_cifar10h_test_provider -- test-style provider
          mirrored by _make_eval_provider: eval transform = ToTensor +
          Normalize only (:117-120), no augmentation, no shuffle, batch 256

  src/probly/method/evidential/classification/torch.py
    :18-25  append_activation_torch -- wrapped model outputs alpha =
          softplus(logits) + 1 directly (so extract's "alpha" is Dirichlet);
          entry point ddu/evidential transforms: classification/common.py:42,
          ddu/_common.py:34 (ddu(base, sn_coeff=3.0))
  src/probly/method/ddu/torch.py
    :316-329  TorchDDUPredictor.forward -> (logits, per_class_log_density);
    :247-263  GaussianMixtureHead.forward returns log(pi_c) + log N(z;mu_c,S_c),
          so logsumexp = marginal log q(z)
  src/probly/quantification/decomposition/evidential.py
    :16   paper EDL convention: E_hat = K / alpha_0; A_hat(CE) = entropy of
          Dirichlet mean alpha/alpha_0 (TU here = that entropy)
  src/probly/quantification/decomposition/ddu.py
    :14-24  paper DDU convention: E_hat = -density; A_hat(CE) = softmax
          entropy; TU = A_hat + E_hat

  configs (loaded verbatim; ONLY method epochs overridden to the AL budget):
    experiments/epistemic_eval/configs/methods/evidential.yaml
    experiments/epistemic_eval/configs/methods/ddu.yaml   (sn_coeff: 3.0)
    experiments/epistemic_eval/configs/datasets/cifar10h.yaml
        training: {optimizer: sgd, lr: 0.1, momentum: 0.9,
        weight_decay: 5.0e-4, nesterov: false, batch_size: 128,
        epochs: 200, schedule: cosine, augmentation, normalization};
        cifar10h.yaml declares no training.method_overrides and no
        training.val_fraction, so fit_uncertainty's defaults (no override,
        val_fraction=0.1) apply -- replicated here

  build_handles.py run-dir layout mirrored by save_native_run:
    handle-field guard (EXPECTED_FIELDS), module.save -> method.pth,
    config.yaml = yaml.safe_dump({"dataset", "method", "seed"},
    sort_keys=True), meta.json = provenance dict. dataset config keeps the
    YAML's RELATIVE loader_kwargs.root ("data/cifar10h") so
    extract_uncertainties/compute_decomposition/compute_metrics --run work
    unmodified when launched from the fork repo root (same convention as
    the W&B bridge run dirs).

Seeding (dseed imported from al_experiment.py): per (family, seed, round)
  fit seed   = dseed("al-native-fit",  family, seed, rnd)  -- model init,
               train shuffling, cuda; passed as fit()'s ``seed`` so it also
               drives setup_determinism inside the wrapper and at extract
  split seed = dseed("al-native-split", family, seed, rnd) -- 90/10
               train/val permutation WITHIN the labeled subset (the fork
               permutes the full 50k with the run seed; here the labeled
               set changes per round so the split is re-drawn per round)

Self-contained: stdlib + numpy + torch + yaml + fork imports only.
"""

from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import dataclasses
import json
import pathlib
import sys

import numpy as np
import torch
import yaml

_HERE = pathlib.Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

HOME = pathlib.Path.home()
ARCHIVE = eueval_paths.PROBLY_RECORD
sys.path.insert(0, str(ARCHIVE))
sys.path.insert(0, str(ARCHIVE / "src"))

from al_experiment import dseed  # noqa: E402  (also inserts ARCHIVE paths)

from experiments.epistemic_eval.datasets.cifar10_canonical import CIFAR10NoMD5  # noqa: E402
from experiments.epistemic_eval.methods import ddu as _ddu_mod  # noqa: E402
from experiments.epistemic_eval.methods import (  # noqa: E402
    evidential_classification as _evid_mod,
)
from experiments.epistemic_eval.methods._base import setup_determinism  # noqa: E402
from experiments.epistemic_eval.scripts.fit_uncertainty import (  # noqa: E402
    _build_full_network_factory,
    _DataLoaderProvider,
    _OneHotCIFAR10,
)

CIFAR_ROOT = str(ARCHIVE / "data/cifar10h")  # absolute; YAML's relative root
#                                              only resolves from the fork cwd

_MODULES = {"evidential": _evid_mod, "ddu": _ddu_mod}
_METHOD_YAML = {"evidential": "evidential.yaml", "ddu": "ddu.yaml"}
_HANDLE_CLS = {
    "evidential": _evid_mod.EvidentialClassificationHandle,
    "ddu": _ddu_mod.DDUHandle,
}
# Same guard as build_handles.py: the run-dir contract breaks silently if
# the fork's handle dataclass ever grows/renames fields.
_EXPECTED_FIELDS = {"state_dict", "head_factory_args", "method_config", "dataset_config", "seed"}


def _module(family: str):
    if family not in _MODULES:
        raise ValueError(f"family must be one of {sorted(_MODULES)}, got {family!r}")
    return _MODULES[family]


def _load_dataset_cfg() -> dict:
    """The fork-of-record's cifar10h.yaml, unchanged (relative root kept)."""
    return yaml.safe_load(
        (ARCHIVE / "experiments/epistemic_eval/configs/datasets/cifar10h.yaml").read_text()
    )


def _load_method_cfg(family: str, epochs: int) -> dict:
    """The fork-of-record's method YAML with only the epochs overridden."""
    cfg = yaml.safe_load(
        (ARCHIVE / f"experiments/epistemic_eval/configs/methods/{_METHOD_YAML[family]}").read_text()
    )
    cfg["epochs"] = int(epochs)  # the sole override: AL epoch budget
    return cfg


def _make_labeled_train_val_providers(
    dataset_config: dict,
    labeled_idx: np.ndarray,
    split_seed: int,
) -> tuple[_DataLoaderProvider, _DataLoaderProvider]:
    """(train, val) providers over the labeled subset only.

    Mirrors fit_uncertainty._make_full_network_cifar10h_train_val_providers
    (fit_uncertainty.py:240-330) exactly -- config-driven transforms, 90/10
    permutation split, one-hot labels, DataLoader flags -- except that the
    permutation runs over ``labeled_idx`` instead of all 50k train rows,
    and the dataset root is absolute (the YAML's is fork-cwd-relative).
    """
    from torchvision import transforms as T  # noqa: PLC0415  (same lazy import as the fork)

    training = dataset_config["training"]
    norm = training["normalization"]
    crop = training["augmentation"].get("random_crop", {})
    train_tf_list = []
    if crop:
        train_tf_list.append(T.RandomCrop(int(crop["size"]), padding=int(crop.get("padding", 0))))
    if training["augmentation"].get("horizontal_flip"):
        train_tf_list.append(T.RandomHorizontalFlip())
    mean = tuple(float(x) for x in norm["mean"])
    std = tuple(float(x) for x in norm["std"])
    train_tf_list.extend([T.ToTensor(), T.Normalize(mean, std)])
    train_transform = T.Compose(train_tf_list)
    val_transform = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    num_classes = int(dataset_config.get("classifier", {}).get("num_classes", 10))
    train_ds_aug = CIFAR10NoMD5(root=CIFAR_ROOT, train=True, transform=train_transform)
    train_ds_clean = CIFAR10NoMD5(root=CIFAR_ROOT, train=True, transform=val_transform)
    one_hot_train = _OneHotCIFAR10(train_ds_aug, num_classes=num_classes)
    one_hot_val = _OneHotCIFAR10(train_ds_clean, num_classes=num_classes)

    labeled_idx = np.sort(np.asarray(labeled_idx, dtype=np.int64))
    n = int(labeled_idx.shape[0])
    val_fraction = float(training.get("val_fraction", 0.1))  # fork default (fit_uncertainty.py:573)
    val_size = max(1, int(val_fraction * n))
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(n)
    val_rows = labeled_idx[perm[:val_size]]
    train_rows = labeled_idx[perm[val_size:]]

    batch_size = int(training.get("batch_size", 128))
    pin_memory = bool(torch.cuda.is_available())
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(one_hot_train, train_rows.tolist()),
        batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin_memory,
    )
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(one_hot_val, val_rows.tolist()),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_memory,
    )
    train_provider = _DataLoaderProvider(
        dataloader=train_loader, n_classes=num_classes,
        indices=train_rows, mode="full_network", feature_dim=None,
    )
    val_provider = _DataLoaderProvider(
        dataloader=val_loader, n_classes=num_classes,
        indices=val_rows, mode="full_network", feature_dim=None,
    )
    return train_provider, val_provider


def _make_eval_provider(
    dataset_config: dict,
    idx: np.ndarray,
    train_split: bool,
    batch_size: int = 256,
) -> _DataLoaderProvider:
    """Test-style provider over dataset rows ``idx`` (canonical order).

    Mirrors extract_uncertainties._make_full_network_cifar10h_test_provider
    (extract_uncertainties.py:94-143): eval transform = ToTensor + Normalize
    only, no augmentation, no shuffle, batch 256, int labels passed through
    (the fork's extract() discards them). Backed by a DataLoader instead of
    pre-materialized batches so 45k-row pool scoring does not hold ~550 MB
    of image tensors; iteration order and per-row content are identical.
    """
    from torchvision import transforms as T  # noqa: PLC0415

    norm = dataset_config["training"]["normalization"]
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(tuple(float(x) for x in norm["mean"]), tuple(float(x) for x in norm["std"])),
    ])
    ds = CIFAR10NoMD5(root=CIFAR_ROOT, train=train_split, transform=transform)
    idx = np.asarray(idx, dtype=np.int64)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, idx.tolist()),
        batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=bool(torch.cuda.is_available()),
    )
    num_classes = int(dataset_config.get("classifier", {}).get("num_classes", 10))
    return _DataLoaderProvider(
        dataloader=loader, n_classes=num_classes,
        indices=idx, mode="full_network", feature_dim=None,
    )


# --------------------------------------------------------------------------
# 1. fit
# --------------------------------------------------------------------------
def fit_native(family: str, labeled_idx: np.ndarray, seed: int, rnd: int, epochs: int):
    """Train the fork method on the labeled subset; return its handle.

    Calls the fork's own fit() (evidential_classification.py:184 /
    ddu.py:233) with the fork-of-record's configs (method epochs overridden
    to the AL budget), a train/val provider pair split 90/10 within the
    labeled subset, and the fork's own ResNet18 model factory. Validation
    tracking is live: the returned handle holds the best-validation-loss
    state (methods/_base.py:369-371), as in the static pipeline.
    """
    module = _module(family)
    dataset_cfg = _load_dataset_cfg()
    method_cfg = _load_method_cfg(family, epochs)
    fit_seed = dseed("al-native-fit", family, seed, rnd)
    split_seed = dseed("al-native-split", family, seed, rnd)
    train_p, val_p = _make_labeled_train_val_providers(dataset_cfg, labeled_idx, split_seed)
    factory, _head_args = _build_full_network_factory(dataset_cfg)
    # fit_uncertainty.py:497 seeds BEFORE fit(): model_factory() runs inside
    # fit() before the wrapper's own setup_determinism call, so the init
    # draw must come from a pre-seeded global RNG.
    setup_determinism(fit_seed)
    handle = module.fit(
        method_config=method_cfg,
        dataset_config=dataset_cfg,
        data_provider=train_p,
        model_factory=factory,
        seed=fit_seed,
        val_data_provider=val_p,
    )
    return handle


# --------------------------------------------------------------------------
# 2. score
# --------------------------------------------------------------------------
def _entropy(p: np.ndarray) -> np.ndarray:
    """Row-wise Shannon entropy (nats) of (n, K) probabilities."""
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)


def score_native(family: str, handle, pool_idx: np.ndarray) -> dict:
    """Score TRAIN-split pool rows with the method's own uncertainty.

    Runs the fork module's extract() over a test-style provider on
    ``pool_idx`` and returns ``{"eu": (n,), "tu": (n,)}`` float64 arrays
    aligned with ``pool_idx`` (row i scores pool_idx[i]; higher = more
    uncertain = acquire first):

      evidential (decomposition/evidential.py:16 conventions):
        eu = K / alpha_0            (Dirichlet vacuity)
        tu = H(alpha / alpha_0)     (entropy of the Dirichlet mean)
      ddu (decomposition/ddu.py:14-24 conventions):
        eu = -log q(z)              (negative GMM feature log-density)
        tu = H(softmax probs) + eu
    """
    module = _module(family)
    pool_idx = np.asarray(pool_idx, dtype=np.int64)
    provider = _make_eval_provider(handle.dataset_config, pool_idx, train_split=True)
    factory, _head_args = _build_full_network_factory(handle.dataset_config)
    out = module.extract(handle, provider, n_samples=1, model_factory=factory)
    if not np.array_equal(out["indices"], pool_idx):
        raise RuntimeError("extract() row order does not match pool_idx")
    if family == "evidential":
        alpha = out["alpha"].astype(np.float64)          # (n, K)
        alpha0 = alpha.sum(axis=1)                       # (n,)
        mean = alpha / alpha0[:, None]
        eu = alpha.shape[1] / alpha0
        tu = _entropy(mean)                              # the "_tu" arm acquires by the fork's A_hat
        au = tu
        tot = tu + eu                                    # fork total = A_hat + E_hat
    else:
        probs = out["probs"].astype(np.float64)          # (n, K)
        density = out["density"].astype(np.float64)      # (n,)
        mean = probs
        eu = -density
        au = _entropy(probs)
        tu = au + eu
        tot = tu
    # loss-specific aleatoric / total (eu is loss-independent for both families)
    au_zo, au_br = 1.0 - mean.max(axis=1), 1.0 - (mean * mean).sum(axis=1)
    return {"eu": eu, "tu": tu, "au": au, "tot": tot,
            "au_zo": au_zo, "tu_zo": au_zo + eu, "au_br": au_br, "tu_br": au_br + eu}


# --------------------------------------------------------------------------
# 3. persist a pipeline-ready run dir
# --------------------------------------------------------------------------
def save_native_run(family: str, handle, run_dir, seed: int, provenance: dict) -> None:
    """Write method.pth / config.yaml / meta.json exactly as build_handles.py.

    The saved run dir is directly consumable by extract_uncertainties /
    compute_decomposition / compute_metrics via ``--run`` when those stages
    are launched from the fork repo root (the dataset config's relative
    ``loader_kwargs.root`` resolves there, as for the W&B bridge runs).
    ``config.yaml``'s method block is the handle's resolved method config
    (the fork-of-record's YAML + the AL epochs override), so ``output_schema`` and
    ``method_module`` dispatch unmodified; the later stages read neither
    ``epochs`` nor any other training key.
    """
    module = _module(family)
    handle_cls = _HANDLE_CLS[family]
    fields = {f.name for f in dataclasses.fields(handle_cls)}
    if fields != _EXPECTED_FIELDS:
        raise RuntimeError(f"{handle_cls.__name__} fields {fields} != expected {_EXPECTED_FIELDS}")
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
# 4. test accuracy under the method's own predictive mean
# --------------------------------------------------------------------------
def native_test_accuracy(family: str, handle) -> float:
    """Top-1 accuracy on the canonical CIFAR-10 test set (10000 rows).

    Predictive mean: Dirichlet mean alpha/alpha_0 for evidential (argmax
    equals argmax alpha), softmax probs for ddu -- both via the fork
    module's extract() on the standard eval provider.
    """
    module = _module(family)
    test_idx = np.arange(10000, dtype=np.int64)
    provider = _make_eval_provider(handle.dataset_config, test_idx, train_split=False)
    factory, _head_args = _build_full_network_factory(handle.dataset_config)
    out = module.extract(handle, provider, n_samples=1, model_factory=factory)
    if family == "evidential":
        alpha = out["alpha"].astype(np.float64)
        preds = (alpha / alpha.sum(axis=1, keepdims=True)).argmax(axis=1)
    else:
        preds = out["probs"].argmax(axis=1)
    labels_ds = CIFAR10NoMD5(root=CIFAR_ROOT, train=False, transform=None)
    labels = np.asarray(labels_ds.targets, dtype=np.int64)
    return float((preds == labels).mean())


__all__ = ["fit_native", "native_test_accuracy", "save_native_run", "score_native"]
