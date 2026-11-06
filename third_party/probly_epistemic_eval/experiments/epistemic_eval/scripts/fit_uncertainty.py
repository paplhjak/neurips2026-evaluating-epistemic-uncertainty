#!/usr/bin/env python3
"""Stage 2 of the pipeline: fit an uncertainty method and save its handle.

The method module named by ``method_module`` in the method config is
imported with :func:`importlib.import_module` and must provide ``fit``,
``save``, ``load`` and ``extract``; a new method needs only a new
module and config. The dataset's ``training.method_overrides`` are
merged into the method config before fitting. Inputs by case:

* ``extraction_mode: linear_probe`` (APPA-REAL): an ``MlpHead`` is
  trained on the cached backbone features
  ``<feature-cache-dir>/<train-split>.npz`` written by
  ``extract_features``.
* ``full_network`` with a method that trains the network (ensemble,
  evidential, DDU): training on the CIFAR-10 training images
  (CIFAR-10H) or on the non-test DCIC folds, with a validation split
  for selecting the best epoch. An ensemble with
  ``ensemble_classifier_paths`` in the dataset config loads the listed
  member checkpoints instead.
* ``full_network`` with any other method (e.g. MC-Dropout): the stage-1
  ``classifier.pth`` of ``train_classifier`` is loaded and wrapped;
  MC-Dropout trains for zero epochs.

Outputs in the run directory (default
``experiments/epistemic_eval/runs/<YYYYMMDD>_main_<method>_<dataset>_seed<N>``):
``method.pth`` (the handle, written by the method module's ``save``)
and ``config.yaml`` (method config, dataset config and seed).

Usage::

    python -m experiments.epistemic_eval.scripts.fit_uncertainty \\
        --method-config <method.yaml> --dataset-config <dataset.yaml> \\
        --seed <N> [--run-dir <dir>] [--feature-cache-dir <dir>] \\
        [--train-split train] [--classifier-state-dict-path <path>]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import importlib
from pathlib import Path
import sys
from typing import Any, Iterator, Literal, cast

import numpy as np
import torch
from torch import nn
import yaml

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.epistemic_eval.methods._base import (  # noqa: E402
    FeatureProvider,
    make_run_id,
    setup_determinism,
)
from probly.method.head import MlpHead  # noqa: E402

#: Uncertainty methods that train the network (or otherwise iterate the
#: training set) in ``fit`` in full_network mode (``ensemble`` only when
#: the dataset config sets no ``ensemble_classifier_paths``). They get
#: real train and validation providers instead of the metadata-only
#: stub used when a stage-1 classifier is loaded.
#:
#:   * ``ensemble``: trains N independent members with derived seeds
#:     (Lakshminarayanan et al. 2017).
#:   * ``evidential``: trains the classifier with the soft-label
#:     evidential cross-entropy (Sensoy et al. 2018).
#:   * ``ddu``: trains the spectral-normalized classifier, then passes
#:     over the training set to fit the GMM density head (Mukhoti et
#:     al. 2023).
#:
#: MC-Dropout is not in the set: in full_network mode it wraps the
#: stage-1 classifier with probly's dropout transformation and runs
#: zero training epochs. A new method that iterates the training data
#: in ``fit`` must be added here.
_FROM_SCRATCH_FULL_NETWORK_METHODS: frozenset[str] = frozenset({
    "ensemble",
    "evidential",
    "ddu",
})


def _resolve_callable(dotted: str) -> Any:  # noqa: ANN401
    """Resolve a dotted path like ``a.b:c`` or ``a.b.c`` to a callable."""
    if ":" in dotted:
        module_path, attr = dotted.split(":", 1)
    else:
        module_path, _, attr = dotted.rpartition(".")
    module = importlib.import_module(module_path)
    return getattr(module, attr)


def _build_full_network_factory(
    dataset_config: dict[str, Any],
) -> tuple[Any, dict[str, Any] | None]:
    """Build a ``model_factory`` callable for ``full_network`` mode.

    Returns ``(factory, head_factory_args)``. ``head_factory_args`` is
    ``None`` because the architecture is the full classifier.

    DCIC datasets (``family == "dcic"``) use a torchvision ``resnet18``
    with ImageNet-pretrained weights (unless ``classifier.pretrained``
    is false) and a new K-class linear head. Other datasets resolve
    ``classifier.architecture`` and call it with ``num_classes`` when
    it accepts that argument.
    """
    if dataset_config.get("family") == "dcic":
        from experiments.epistemic_eval.datasets.dcic import (  # noqa: PLC0415
            make_resnet18_factory,
        )

        classifier_cfg = dataset_config.get("classifier", {})
        num_classes = int(classifier_cfg.get("num_classes", 0))
        pretrained = bool(classifier_cfg.get("pretrained", True))
        return make_resnet18_factory(
            num_classes=num_classes, pretrained=pretrained
        ), None

    classifier_cfg = dataset_config.get("classifier", {})
    arch = classifier_cfg["architecture"]
    cls_or_fn = _resolve_callable(arch)
    num_classes = int(classifier_cfg.get("num_classes", 0))

    def factory() -> nn.Module:
        # Many torchvision factories take num_classes; ResNet18 from
        # probly_benchmark takes none. Try with kwargs first, fall back.
        try:
            return cls_or_fn(num_classes=num_classes)  # type: ignore[call-arg]
        except TypeError:
            return cls_or_fn()

    return factory, None


def _build_head_factory(
    dataset_config: dict[str, Any],
    method_config: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Build a ``model_factory`` callable for ``linear_probe`` mode.

    Returns ``(factory, head_factory_args)``. ``head_factory_args``
    is the kwargs dict used by the factory; saved into the handle so
    extraction can reconstruct the architecture.
    """
    backbone_cfg = dataset_config.get("backbone", {})
    head_cfg = dataset_config.get("head", {})
    in_features = int(backbone_cfg.get("feature_dim", 0))
    num_classes = int(dataset_config.get("metadata", {}).get("num_classes", 0))
    if num_classes == 0:
        # Fall back to a top-level ``num_classes`` key, which the test
        # configs use.
        num_classes = int(dataset_config.get("num_classes", 0))
    hidden = int(head_cfg.get("hidden", 256))
    dropout_p = float(method_config.get("head_dropout_p", 0.1))
    args: dict[str, Any] = {
        "in_features": in_features,
        "num_classes": num_classes,
        "hidden": hidden,
        "dropout_p": dropout_p,
    }

    def factory() -> nn.Module:
        return MlpHead(
            in_features=int(args["in_features"]),
            num_classes=int(args["num_classes"]),
            hidden=int(args["hidden"]),
            dropout_p=float(args["dropout_p"]),
        )

    return factory, args


class _OneHotCIFAR10(torch.utils.data.Dataset):  # type: ignore[type-arg]
    """Wraps ``CIFAR10NoMD5`` so ``__getitem__`` returns one-hot labels.

    The from-scratch UQ training paths (ensemble per-member, evidential,
    ddu) compute soft-label cross-entropy
    ``-(y * log_probs).sum(dim=1).mean()`` against ``(B, K)`` float
    targets. CIFAR10NoMD5 yields ``(image, int)``; this thin wrapper
    one-hots the int into a ``(K,)`` float tensor at fetch time so the
    DataLoader's default collate stacks ``y`` into ``(B, K)`` directly.
    """

    def __init__(self, base: Any, num_classes: int) -> None:
        self.base = base
        self.num_classes = int(num_classes)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.base[idx]
        y_oh = torch.zeros(self.num_classes, dtype=torch.float32)
        y_oh[int(y)] = 1.0
        return x, y_oh


@dataclass
class _DataLoaderProvider:
    """A ``FeatureProvider``-shaped wrapper around a torch ``DataLoader``.

    Mirrors :class:`experiments.epistemic_eval.datasets.dcic._DataLoaderProvider`.
    Iterating the ``DataLoader`` anew in every epoch reshuffles the data
    and draws new random augmentations (``RandomCrop``,
    ``RandomHorizontalFlip``); a list of pre-built batches would reuse a
    single augmentation draw in all epochs.
    """

    dataloader: torch.utils.data.DataLoader[Any]
    n_classes: int
    indices: np.ndarray
    mode: Literal["full_network", "linear_probe"] = "full_network"
    feature_dim: int | None = None
    batches: list[tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        return iter(self.dataloader)

    def __len__(self) -> int:
        return len(self.dataloader)

    @property
    def n_samples(self) -> int:
        return int(self.indices.shape[0])


def _make_full_network_cifar10h_train_provider(
    dataset_config: dict[str, Any],
    batch_size: int = 128,
) -> FeatureProvider:
    """Return only the train provider for CIFAR-10H.

    Calls :func:`_make_full_network_cifar10h_train_val_providers` with
    its default seed and validation fraction and drops the validation
    provider. :func:`main` uses the train-val variant, which enables
    selecting the epoch with the lowest validation loss.
    """
    train_provider, _val_provider = _make_full_network_cifar10h_train_val_providers(
        dataset_config, batch_size=batch_size
    )
    return train_provider


def _make_full_network_cifar10h_train_val_providers(
    dataset_config: dict[str, Any],
    *,
    seed: int = 0,
    val_fraction: float = 0.1,
    batch_size: int = 128,
) -> tuple[FeatureProvider, FeatureProvider]:
    """Build (train, val) providers for from-scratch UQ training on CIFAR-10H.

    Uses the same split as the base-classifier trainer
    (``train_classifier``): a permutation seeded with ``seed`` splits
    the 50k CIFAR-10 training images 90/10 by default. Labels are
    one-hot CIFAR-10 labels (one label per image). The train side
    applies random crop, horizontal flip and normalization; the
    validation side applies only normalization and is not shuffled, so
    val_loss is comparable across epochs. The validation provider feeds
    :func:`_base.train_with_val_tracking`, so the methods that train
    the network (ensemble, evidential, ddu) keep the state with the
    lowest validation loss rather than the final-epoch state.
    """
    from torchvision import transforms as T  # noqa: PLC0415

    from experiments.epistemic_eval.datasets.cifar10_canonical import (  # noqa: PLC0415
        CIFAR10NoMD5,
    )

    norm = dataset_config["training"]["normalization"]
    crop = dataset_config["training"]["augmentation"].get("random_crop", {})
    train_transforms_list: list[Any] = []
    if crop:
        train_transforms_list.append(
            T.RandomCrop(int(crop["size"]), padding=int(crop.get("padding", 0)))
        )
    if dataset_config["training"]["augmentation"].get("horizontal_flip"):
        train_transforms_list.append(T.RandomHorizontalFlip())
    train_transforms_list.extend([
        T.ToTensor(),
        T.Normalize(tuple(float(x) for x in norm["mean"]), tuple(float(x) for x in norm["std"])),
    ])
    train_transform = T.Compose(train_transforms_list)
    val_transform = T.Compose([
        T.ToTensor(),
        T.Normalize(tuple(float(x) for x in norm["mean"]), tuple(float(x) for x in norm["std"])),
    ])

    cifar_root = dataset_config.get("loader_kwargs", {}).get("root", "data/cifar10h")
    num_classes = int(dataset_config.get("classifier", {}).get("num_classes", 10))
    train_ds_aug = CIFAR10NoMD5(root=cifar_root, train=True, transform=train_transform)
    train_ds_clean = CIFAR10NoMD5(root=cifar_root, train=True, transform=val_transform)
    one_hot_train = _OneHotCIFAR10(train_ds_aug, num_classes=num_classes)
    one_hot_val = _OneHotCIFAR10(train_ds_clean, num_classes=num_classes)

    n = len(one_hot_train)
    val_size = max(1, int(val_fraction * n))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_idx = perm[:val_size].tolist()
    train_idx = perm[val_size:].tolist()

    train_subset = torch.utils.data.Subset(one_hot_train, train_idx)
    val_subset = torch.utils.data.Subset(one_hot_val, val_idx)

    pin_memory = bool(torch.cuda.is_available())
    train_loader: torch.utils.data.DataLoader[Any] = torch.utils.data.DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader: torch.utils.data.DataLoader[Any] = torch.utils.data.DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    train_provider = _DataLoaderProvider(
        dataloader=train_loader,
        n_classes=num_classes,
        indices=np.asarray(train_idx, dtype=np.int64),
        mode="full_network",
        feature_dim=None,
    )
    val_provider = _DataLoaderProvider(
        dataloader=val_loader,
        n_classes=num_classes,
        indices=np.asarray(val_idx, dtype=np.int64),
        mode="full_network",
        feature_dim=None,
    )
    return cast("FeatureProvider", train_provider), cast("FeatureProvider", val_provider)


def _make_full_network_stub_provider(
    dataset_config: dict[str, Any],
) -> FeatureProvider:
    """Build a metadata-only stub provider for methods that do not train.

    Full-network MC-Dropout loads the stage-1 classifier, applies
    ``probly.method.dropout()`` and saves the handle; with zero epochs,
    :func:`mc_dropout.fit` never iterates the provider. The same holds
    for :func:`ensemble.fit` when ``ensemble_classifier_paths`` is set:
    it loads ``N`` state dicts from disk.

    Test images are read at extraction time. The stub carries the
    ``n_classes`` metadata for the handle and no batches.
    """
    classifier_cfg = dataset_config.get("classifier", {})
    num_classes = int(classifier_cfg.get("num_classes", 0)) or int(
        dataset_config.get("metadata", {}).get("num_classes", 0)
    )
    return FeatureProvider(
        batches=[],
        mode="full_network",
        feature_dim=None,
        n_classes=max(num_classes, 1),
        indices=np.zeros(0, dtype=np.int64),
    )


def _resolve_classifier_state_dict_path(
    dataset_config: dict[str, Any],
    seed: int,
    explicit: Path | None,
) -> Path:
    """Resolve the path to stage 1's ``classifier.pth``.

    Resolution order: explicit ``--classifier-state-dict-path`` arg ->
    ``dataset_config['classifier']['pretrained_classifier_path']`` ->
    default at ``runs/<basecls_run_id>/classifier.pth`` where
    ``basecls_run_id`` is :func:`make_run_id` with ``method='basecls'``.
    """
    if explicit is not None:
        return Path(explicit)
    classifier_cfg = dataset_config.get("classifier", {})
    pretrained = classifier_cfg.get("pretrained_classifier_path")
    if pretrained:
        return Path(pretrained)
    return (
        _REPO_ROOT
        / "experiments/epistemic_eval/runs"
        / make_run_id(method="basecls", dataset=str(dataset_config["name"]), seed=seed)
        / "classifier.pth"
    )


def _load_classifier_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """Load a classifier state_dict from disk.

    Accepts a raw ``state_dict`` (as written by :mod:`train_classifier`)
    or a ``{"state_dict": ...}`` checkpoint.
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(blob, dict) and "state_dict" in blob and isinstance(blob["state_dict"], dict):
        return {k: v.detach().cpu() for k, v in blob["state_dict"].items()}
    return {k: v.detach().cpu() for k, v in blob.items()}


def _wrap_factory_with_state_dict(
    base_factory: Any,  # noqa: ANN401
    state_dict: dict[str, torch.Tensor],
) -> Any:  # noqa: ANN401
    """Return a factory that calls ``base_factory()`` and loads ``state_dict``.

    A method's ``fit`` may call the factory more than once; each call
    builds a new ``nn.Module``, and ``load_state_dict`` copies the
    tensors into it, so the returned models share no parameters.
    """

    def factory() -> nn.Module:
        model = base_factory()
        model.load_state_dict(state_dict)
        return model

    return factory


def _make_linear_probe_provider(
    dataset_config: dict[str, Any],
    cache_dir: Path,
    split: str,
    batch_size: int = 128,
) -> FeatureProvider:
    """Build a feature-mode provider from cached ``.npz`` features.

    Reads ``<cache_dir>/<split>.npz``. The ``targets`` array written by
    ``extract_features`` (for APPA-REAL, the annotator distribution of
    each image as a row-stochastic vector) provides the training
    labels. A cache without ``targets``, such as those of the synthetic
    test fixtures, gets uniform placeholder labels. Raises
    ``FileNotFoundError`` if the cache file is missing.
    """
    cache_file = cache_dir / f"{split}.npz"
    if not cache_file.exists():
        msg = f"feature cache not found at {cache_file}; run extract_features.py first."
        raise FileNotFoundError(msg)
    blob = np.load(cache_file, allow_pickle=True)
    features = np.asarray(blob["features"], dtype=np.float32)
    n = features.shape[0]
    feature_dim = int(features.shape[1])
    num_classes = int(dataset_config.get("metadata", {}).get("num_classes", 0))
    if "targets" in blob.files:
        labels = np.asarray(blob["targets"], dtype=np.float32)
        if num_classes <= 0:
            num_classes = int(labels.shape[1])
    else:
        labels = np.full(
            (n, max(num_classes, 1)), 1.0 / max(num_classes, 1), dtype=np.float32
        )
    indices = np.arange(n, dtype=np.int64)
    batches = []
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        x = torch.from_numpy(features[start:stop])
        y = torch.from_numpy(labels[start:stop])
        batches.append((x, y))
    return FeatureProvider(
        batches=batches,
        mode="linear_probe",
        feature_dim=feature_dim,
        n_classes=max(num_classes, 1),
        indices=indices,
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point. See module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument(
        "--feature-cache-dir",
        type=Path,
        default=_REPO_ROOT / "data" / "appa_real_features",
    )
    parser.add_argument("--train-split", type=str, default="train")
    parser.add_argument(
        "--classifier-state-dict-path",
        type=Path,
        default=None,
        help=(
            "Override the auto-resolved path to stage 1's classifier.pth "
            "(full-network mode only). Default: "
            "runs/<basecls_<dataset>_seed<N>>/classifier.pth."
        ),
    )
    args = parser.parse_args(argv)

    method_config = yaml.safe_load(args.method_config.read_text())
    dataset_config = yaml.safe_load(args.dataset_config.read_text())

    setup_determinism(args.seed)

    method_module = importlib.import_module(method_config["method_module"])
    extraction_mode = dataset_config.get("extraction_mode", "full_network")

    method_config_with_args = dict(method_config)

    # A dataset config can override method hyperparameters through
    # ``training.method_overrides``. The method YAMLs hold the recipe
    # shared by all methods; the overrides adapt it per dataset (a
    # 224x224 ImageNet-pretrained backbone needs different
    # hyperparameters than a 32x32 ResNet trained from scratch on
    # CIFAR-10). Unknown keys are passed through; the wrappers ignore
    # keys they do not read.
    method_overrides = (
        dataset_config.get("training", {}).get("method_overrides", {}) or {}
    )
    if method_overrides:
        method_config_with_args.update(dict(method_overrides))

    val_provider: FeatureProvider | None = None
    if extraction_mode == "linear_probe":
        factory, head_factory_args = _build_head_factory(dataset_config, method_config)
        provider = _make_linear_probe_provider(
            dataset_config, args.feature_cache_dir, args.train_split
        )
        if head_factory_args is not None:
            method_config_with_args["head_factory_args"] = head_factory_args
    else:
        # Full network: three cases, depending on whether the method
        # trains the network and whether member checkpoints are given.
        #
        # 1. ``ensemble`` with ``ensemble_classifier_paths`` in the
        #    dataset config: :func:`ensemble.fit` loads the N member
        #    checkpoints itself; it gets a stub provider and the base
        #    factory, and nothing is trained.
        # 2. Otherwise, a method in ``_FROM_SCRATCH_FULL_NETWORK_METHODS``
        #    (ensemble, evidential, ddu): build train and validation
        #    providers (CIFAR-10H or DCIC) so that the wrapper's fit()
        #    iterates real data, and pass the unwrapped base factory, so
        #    each ``model_factory()`` call yields a new model. Other
        #    datasets raise NotImplementedError.
        # 3. Any other method (e.g. MC-Dropout): load the stage-1
        #    classifier, wrap the factory with its state dict, and skip
        #    training of MC-Dropout via ``epochs = 0``.
        method_name = method_config.get("name")
        base_factory, _ = _build_full_network_factory(dataset_config)

        if method_name == "ensemble" and dataset_config.get("ensemble_classifier_paths"):
            # Path 1.
            provider = _make_full_network_stub_provider(dataset_config)
            factory = base_factory
        elif method_name in _FROM_SCRATCH_FULL_NETWORK_METHODS:
            # Path 2: full-network training (ensemble, evidential, ddu).
            # All three iterate the train provider in fit() (ensemble:
            # per-member training; evidential: classifier training under
            # the evidential cross-entropy; ddu: classifier training,
            # then the GMM density-head fit on encoder features).
            # CIFAR-10H uses the CIFAR-10 training images; a DCIC
            # dataset trains on the folds other than the seed's test
            # fold.
            dataset_name = dataset_config.get("name")
            if dataset_name == "cifar10h":
                training_block = dataset_config.get("training", {}) or {}
                provider, val_provider = _make_full_network_cifar10h_train_val_providers(
                    dataset_config,
                    seed=args.seed,
                    val_fraction=float(training_block.get("val_fraction", 0.1)),
                    batch_size=int(training_block.get("batch_size", 128)),
                )
            elif dataset_config.get("family") == "dcic":
                from experiments.epistemic_eval.datasets.dcic import (  # noqa: PLC0415
                    build_train_val_providers,
                )

                training_block = dataset_config.get("training", {}) or {}
                provider, val_provider = build_train_val_providers(
                    dataset_config,
                    seed=args.seed,
                    val_fraction=float(training_block.get("val_fraction", 0.1)),
                    batch_size=int(training_block.get("batch_size", 32)),
                    num_workers=int(training_block.get("num_workers", 0)),
                )
                # The configured head size must equal the loader's
                # n_classes (the number of distinct labels in
                # annotations.json): the training loop multiplies (B, K)
                # soft labels by (B, K) log-probabilities, so a mismatch
                # fails at the first batch.
                declared_num_classes = int(
                    dataset_config.get("classifier", {}).get("num_classes", 0)
                )
                if int(provider.n_classes) != declared_num_classes:
                    msg = (
                        f"DCIC dataset {dataset_name!r}: classifier.num_classes="
                        f"{declared_num_classes} disagrees with the loader's "
                        f"n_classes={provider.n_classes} (unique labels in "
                        f"annotations.json). Fix the dataset YAML so the head "
                        f"matches the data."
                    )
                    raise ValueError(msg)
            else:
                msg = (
                    f"from-scratch full-network training for method "
                    f"{method_name!r} is not wired for dataset "
                    f"{dataset_name!r}. Either provide "
                    f"`ensemble_classifier_paths` in the dataset config "
                    f"or extend fit_uncertainty.py with a per-dataset "
                    f"training provider."
                )
                raise NotImplementedError(msg)
            factory = base_factory
        else:
            # Path 3.
            provider = _make_full_network_stub_provider(dataset_config)
            classifier_path = _resolve_classifier_state_dict_path(
                dataset_config, args.seed, args.classifier_state_dict_path
            )
            if not classifier_path.exists():
                print(
                    f"missing stage-1 classifier at {classifier_path}; run "
                    "train_classifier.py first or pass "
                    "--classifier-state-dict-path.",
                    file=sys.stderr,
                )
                return 1
            state_dict = _load_classifier_state_dict(classifier_path)
            factory = _wrap_factory_with_state_dict(base_factory, state_dict)
            # Skip training: MC-Dropout only wraps the loaded model with
            # probly.method.dropout and saves the handle. epochs=0 skips
            # the training loop in mc_dropout._train_mc_dropout_model.
            if method_name == "mc_dropout":
                method_config_with_args["epochs"] = 0

    fit_kwargs: dict[str, Any] = {
        "method_config": method_config_with_args,
        "dataset_config": dataset_config,
        "data_provider": provider,
        "model_factory": factory,
        "seed": args.seed,
    }
    # Pass the validation provider only when one exists, so that test
    # doubles without a ``val_data_provider`` parameter also work.
    if val_provider is not None:
        fit_kwargs["val_data_provider"] = val_provider
    handle = method_module.fit(**fit_kwargs)

    run_dir = args.run_dir or (
        _REPO_ROOT / "experiments/epistemic_eval/runs"
        / make_run_id(method_config["name"], dataset_config["name"], args.seed)
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    method_module.save(handle, run_dir / "method.pth")

    merged = {"method": method_config, "dataset": dataset_config, "seed": args.seed}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(merged, sort_keys=True))

    print(f"method handle written to {run_dir / 'method.pth'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
