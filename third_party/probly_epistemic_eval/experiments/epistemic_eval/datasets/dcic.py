"""DCIC adapter for the epistemic-eval pipeline.

Connects the DCIC datasets (Schmarje et al. 2022; loaders in
:mod:`probly.datasets.torch`) to the experiment pipeline. It handles:

* **Test fold per seed.** DCIC ships predefined 5-fold splits encoded
  in the image paths (the second path component, e.g.
  ``"Plankton/part1/img.png"`` -> ``"part1"``). The fold names are read
  from the image paths rather than hard-coded: :func:`pick_test_fold`
  sorts them lexicographically and makes ``sorted_folds[seed %
  len(folds)]`` the test fold of a run. The other folds form the
  training pool, from which :func:`split_train_val_indices` holds out a
  seeded random validation fraction (10% by default). Seeds 0 to 4
  therefore use each of the five folds once as the test fold, a full
  5-fold cross-validation.
* **Deterministic class order and p*.** probly's
  :class:`probly.datasets.torch.DCICDataset` builds ``label_mappings``
  from a ``set()``, whose iteration order depends on
  ``PYTHONHASHSEED``. The column order of ``targets`` can then differ
  between processes and break the alignment between cached predictions
  and the cached annotator distribution p*. Every loader is therefore
  wrapped in :class:`_DeterministicDCIC`, which orders the classes by
  ``str(label)`` and rebuilds ``targets``; the p* of an image is the
  normalized histogram of its annotator votes.
* **Backbone.** All DCIC datasets use a torchvision ``resnet18`` with
  ImageNet-pretrained weights and a new K-class linear head (see
  :func:`make_resnet18_factory`).

The provider builders :func:`build_test_provider`,
:func:`build_full_train_provider` and :func:`build_train_val_providers`
wrap a DCIC dataset in a torch :class:`~torch.utils.data.DataLoader`
and adapt it to the :class:`FeatureProvider` interface. Images are
loaded lazily per batch, so the providers do not hold the 224x224
inputs in memory as float32.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
from torchvision.models import ResNet18_Weights, resnet18

from probly.datasets.torch import (
    Benthic,
    DCICDataset,
    MiceBone,
    Pig,
    Plankton,
    QualityMRI,
    Synthetic,
    Treeversity1,
    Treeversity6,
    Turkey,
)

from experiments.epistemic_eval.methods._base import FeatureProvider


#: The nine DCIC datasets handled by this adapter. ``CIFAR10HDCIC`` is
#: not included: CIFAR-10H has its own path in the pipeline (torchvision
#: CIFAR-10 layout), so the DCIC-format copy would add the same images
#: again.
DCIC_LOADERS: dict[str, type[DCICDataset]] = {
    "Benthic": Benthic,
    "MiceBone": MiceBone,
    "Pig": Pig,
    "Plankton": Plankton,
    "QualityMRI": QualityMRI,
    "Synthetic": Synthetic,
    "Treeversity#1": Treeversity1,
    "Treeversity#6": Treeversity6,
    "Turkey": Turkey,
}

#: Number of folds in the DCIC release. The fold names are read from
#: the image paths, and :func:`pick_test_fold` takes the seed modulo
#: the number of folds found there, not modulo this constant.
DCIC_NUM_FOLDS: int = 5

#: ImageNet normalization constants of the pretrained torchvision
#: ResNet-18; all DCIC datasets use them because they share this
#: backbone.
_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

#: Input resolution used for the torchvision ResNet-18.
_RESNET18_INPUT_SIZE: int = 224


def pick_test_fold(seed: int, fold_names: Iterable[str]) -> str:
    """Pick the seed-derived test fold from the fold names found on disk.

    Convention: sort the distinct fold names lexicographically and
    pick index ``seed % len(folds)``. The fold names are not
    hard-coded, so any naming of the folds works.

    The function is not called ``test_fold_for_seed`` because pytest
    collects functions whose names begin with ``test_`` as test cases.

    Args:
        seed: The run's root seed.
        fold_names: Iterable of fold names found on disk (the keys of
            :func:`fold_indices`).

    Returns:
        One of the fold names from ``fold_names``.

    Raises:
        ValueError: If ``fold_names`` is empty.
    """
    sorted_folds = sorted(set(fold_names))
    if not sorted_folds:
        msg = "no folds found; cannot derive a test fold from the seed."
        raise ValueError(msg)
    return sorted_folds[int(seed) % len(sorted_folds)]


def _resolve_loader(dataset_name: str) -> type[DCICDataset]:
    """Look up a DCIC loader class by dataset name."""
    loader = DCIC_LOADERS.get(dataset_name)
    if loader is None:
        msg = (
            f"unknown DCIC dataset {dataset_name!r}; expected one of "
            f"{sorted(DCIC_LOADERS)!r}."
        )
        raise KeyError(msg)
    return loader


class _DeterministicDCIC(torch.utils.data.Dataset):
    """Wrap a ``DCICDataset`` with a deterministic class order.

    probly's ``DCICDataset`` builds ``label_mappings`` from a ``set()``
    whose iteration order depends on ``PYTHONHASHSEED``, so the column
    index of a class in ``targets`` can differ between processes. This
    wrapper numbers the classes in ``str(label)`` order, rebuilds
    ``targets`` to match, and exposes ``image_paths``, ``targets``,
    ``label_mappings``, ``num_classes`` and a ``transform`` property
    like the upstream class.

    With ``first_order=True`` (the default) the target of an image is
    its annotator distribution p*: the histogram of its annotator votes
    over the classes, normalized to sum to 1. With
    ``first_order=False`` it is one class index sampled from that
    distribution.

    The wrapped instance's ``image_labels`` and images are not copied;
    only ``label_mappings`` and ``targets`` are derived anew on the
    wrapper. Images are loaded through the wrapped instance.
    """

    def __init__(
        self,
        wrapped: DCICDataset,
        *,
        first_order: bool = True,
    ) -> None:
        self._wrapped = wrapped
        self._first_order = bool(first_order)
        unique_labels = sorted(
            {label for labels in wrapped.image_labels.values() for label in labels},
            key=str,
        )
        self.label_mappings: dict[Any, int] = {
            label: idx for idx, label in enumerate(unique_labels)
        }
        self.num_classes: int = len(unique_labels)
        self.image_paths: list[str] = list(wrapped.image_paths)
        self.targets: list[torch.Tensor] = []
        for img_path in self.image_paths:
            labels = wrapped.image_labels[img_path]
            label_indices = [self.label_mappings[label] for label in labels]
            dist = torch.bincount(
                torch.tensor(label_indices), minlength=self.num_classes
            ).float()
            dist /= dist.sum()
            if self._first_order:
                self.targets.append(dist)
            else:
                self.targets.append(torch.multinomial(dist, 1).squeeze())

    @property
    def transform(self) -> Callable[..., Any] | None:
        """Pass-through to the wrapped instance's transform slot."""
        return self._wrapped.transform

    @transform.setter
    def transform(self, value: Callable[..., Any] | None) -> None:
        self._wrapped.transform = value

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[Any, torch.Tensor]:
        # Reuse the wrapped __getitem__ for image loading and transforms,
        # but return the target in the deterministic class order.
        image, _ = self._wrapped[index]
        return image, self.targets[index]


def _build_loader(
    dataset_name: str,
    data_root: Path,
    transform: Callable[..., Any] | None,
) -> _DeterministicDCIC:
    """Instantiate ``dataset_name``'s loader against ``data_root`` with ``transform``.

    ``data_root`` is the parent directory, e.g. ``data/``; the loader
    class appends ``<DatasetName>/annotations.json``.
    """
    loader_cls = _resolve_loader(dataset_name)
    raw = loader_cls(Path(data_root), transform=transform)
    return _DeterministicDCIC(raw)


def _extract_fold_name(image_path: str) -> str:
    """Return the fold name from a relative image path.

    The second component of the image path is the DCIC fold name, e.g.
    ``"Plankton/part1/img.png"`` -> ``"part1"``. Paths without a second
    component map to ``"unknown_fold"``.
    """
    parts = Path(image_path).parts
    return parts[1] if len(parts) > 1 else "unknown_fold"


def fold_indices(loader: _DeterministicDCIC) -> dict[str, list[int]]:
    """Group dataset indices by fold name from the image paths.

    The fold name is extracted from the second component of each
    image path (e.g. ``"Plankton/part1/img.png"`` -> ``"part1"``).
    Datasets without a fold component fall under ``"unknown_fold"``.
    """
    out: dict[str, list[int]] = {}
    for index, image_path in enumerate(loader.image_paths):
        fold = _extract_fold_name(image_path)
        out.setdefault(fold, []).append(index)
    return out


def split_test_train_indices(
    loader: _DeterministicDCIC,
    seed: int,
) -> tuple[str, list[int], list[int]]:
    """Pick the test fold with :func:`pick_test_fold` and partition the indices.

    Returns ``(test_fold, train_indices, test_indices)``. The train
    indices are all images whose fold is not the test fold, grouped by
    fold in order of first appearance. ``train_indices`` is not split
    into training and validation here; callers that need a validation
    set call :func:`split_train_val_indices` on it.

    Raises:
        ValueError: If the loader contains no images, so that there is
            no fold.
        KeyError: If the seed-derived test fold has no images.
    """
    indices_by_fold = fold_indices(loader)
    fold = pick_test_fold(seed, indices_by_fold.keys())
    test_indices = indices_by_fold.get(fold, [])
    if not test_indices:
        msg = (
            f"DCIC fold {fold!r} (derived from seed={seed}) is empty; "
            f"available folds with sizes: "
            f"{ {k: len(v) for k, v in indices_by_fold.items()}!r}."
        )
        raise KeyError(msg)
    train_indices = [
        idx
        for f, indices in indices_by_fold.items()
        if f != fold
        for idx in indices
    ]
    return fold, train_indices, test_indices


def split_train_val_indices(
    train_indices: Iterable[int],
    seed: int,
    val_fraction: float = 0.1,
) -> tuple[list[int], list[int]]:
    """Hold out a validation subset of ``train_indices``.

    ``train_indices`` is permuted with ``np.random.default_rng(seed)``;
    the first ``int(n * (1 - val_fraction))`` permuted indices form the
    training set and the rest the validation set. Used by
    :func:`build_train_val_providers`.
    """
    indices = list(train_indices)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(indices))
    split = int(len(indices) * (1 - float(val_fraction)))
    shuffled = [indices[p] for p in perm]
    return shuffled[:split], shuffled[split:]


def build_transform(*, train: bool) -> T.Compose:
    """Build the DCIC image transform.

    ``RandomHorizontalFlip`` (training only) -> ``Resize(224, 224)`` ->
    ``ToTensor`` -> ImageNet normalization. ``ToTensor`` and
    ``Normalize`` come last because the earlier steps operate on PIL
    images.
    """
    steps: list[Any] = []
    if train:
        steps.append(T.RandomHorizontalFlip())
    steps.extend(
        [
            T.Resize((_RESNET18_INPUT_SIZE, _RESNET18_INPUT_SIZE)),
            T.ToTensor(),
            T.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ]
    )
    return T.Compose(steps)


@dataclass
class _DataLoaderProvider:
    """A FeatureProvider-shaped wrapper around a torch ``DataLoader``.

    Provides the :class:`FeatureProvider` interface (``__iter__``,
    ``__len__``, ``mode``, ``n_classes``, ``indices``, ``feature_dim``,
    ``n_samples``) but leaves image loading to the DataLoader instead
    of preloading every batch into memory as float32. At 224x224, the
    DCIC input tensors would otherwise take several GB of RAM per
    provider.
    """

    dataloader: DataLoader[Any]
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


def _make_provider(
    dataset_name: str,
    data_root: Path,
    indices: list[int],
    *,
    train: bool,
    augment: bool,
    batch_size: int,
    num_workers: int,
) -> FeatureProvider:
    """Build a FeatureProvider for a slice of a DCIC dataset.

    A fresh loader is instantiated with the transform of
    :func:`build_transform` (with augmentation if ``augment``),
    restricted to ``indices`` with a ``Subset`` and wrapped in a torch
    DataLoader that shuffles if both ``train`` and ``augment`` are set.
    The returned :class:`_DataLoaderProvider` provides the
    FeatureProvider interface.
    """
    transform = build_transform(train=augment)
    loader = _build_loader(dataset_name, data_root, transform=transform)
    if not indices:
        msg = (
            f"empty index list for DCIC dataset {dataset_name!r}; "
            f"the loader has {len(loader)} total images but the seed-derived "
            f"slice was empty. Check the fold mapping and dataset on-disk layout."
        )
        raise ValueError(msg)
    subset = Subset(loader, list(indices))
    pin_memory = bool(torch.cuda.is_available())
    dataloader: DataLoader[Any] = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=bool(train and augment),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    provider = _DataLoaderProvider(
        dataloader=dataloader,
        n_classes=int(loader.num_classes),
        indices=np.asarray(indices, dtype=np.int64),
        mode="full_network",
        feature_dim=None,
    )
    return cast("FeatureProvider", provider)


def build_test_provider(
    dataset_config: dict[str, Any],
    seed: int,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
) -> FeatureProvider:
    """Build a test-time provider for the seed-derived test fold.

    No augmentation, no shuffling. Used by :mod:`extract_uncertainties`
    for test-time inference.

    Args:
        dataset_config: Resolved DCIC dataset config (must declare
            ``loader_kwargs.root`` and ``loader.dcic_name``).
        seed: Run seed; the test fold is chosen by
            :func:`pick_test_fold`.
        batch_size: Per-DataLoader-batch size.
        num_workers: Number of DataLoader workers.

    Returns:
        A :class:`FeatureProvider`-shaped object whose batches yield
        ``(images_3HW_float, soft_labels_K_float)`` tuples.
    """
    data_root = _data_root_from_config(dataset_config)
    dataset_name = _dataset_name_from_config(dataset_config)
    loader = _build_loader(dataset_name, data_root, transform=None)
    _, _, test_indices = split_test_train_indices(loader, seed)
    return _make_provider(
        dataset_name,
        data_root,
        test_indices,
        train=False,
        augment=False,
        batch_size=batch_size,
        num_workers=num_workers,
    )


def build_full_train_provider(
    dataset_config: dict[str, Any],
    seed: int,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    augment: bool = True,
) -> FeatureProvider:
    """Build a training provider over all images outside the test fold.

    No validation split. With ``augment=True`` the images are augmented
    and shuffled.
    """
    data_root = _data_root_from_config(dataset_config)
    dataset_name = _dataset_name_from_config(dataset_config)
    loader = _build_loader(dataset_name, data_root, transform=None)
    _, train_indices, _ = split_test_train_indices(loader, seed)
    return _make_provider(
        dataset_name,
        data_root,
        train_indices,
        train=True,
        augment=augment,
        batch_size=batch_size,
        num_workers=num_workers,
    )


def build_train_val_providers(
    dataset_config: dict[str, Any],
    seed: int,
    *,
    val_fraction: float = 0.1,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[FeatureProvider, FeatureProvider]:
    """Build (train, val) providers from the images outside the test fold.

    The four non-test folds are split into training and validation
    sets by :func:`split_train_val_indices` (``val_fraction`` 0.1 by
    default). Used by ``train_classifier`` (early stopping on the
    validation loss) and by ``fit_uncertainty`` for the from-scratch UQ
    methods (state with the lowest validation loss). The validation
    provider has no augmentation, so the validation loss is comparable
    across epochs.
    """
    data_root = _data_root_from_config(dataset_config)
    dataset_name = _dataset_name_from_config(dataset_config)
    loader = _build_loader(dataset_name, data_root, transform=None)
    _, train_indices, _ = split_test_train_indices(loader, seed)
    train_idx, val_idx = split_train_val_indices(
        train_indices, seed=seed, val_fraction=val_fraction
    )
    train_provider = _make_provider(
        dataset_name,
        data_root,
        train_idx,
        train=True,
        augment=True,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    val_provider = _make_provider(
        dataset_name,
        data_root,
        val_idx,
        train=False,
        augment=False,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    return train_provider, val_provider


def make_resnet18_factory(
    num_classes: int,
    *,
    pretrained: bool = True,
) -> Callable[[], nn.Module]:
    """Build a callable that constructs a torchvision ResNet-18 with K-class head.

    The encoder is initialized from ``ResNet18_Weights.IMAGENET1K_V1``
    when ``pretrained=True``; the final fully connected layer is
    replaced with a fresh ``nn.Linear(512, num_classes)``.

    Args:
        num_classes: Output dimension of the classifier head.
        pretrained: Whether to load ImageNet-pretrained weights for
            the encoder. Training uses ``True``; ``False`` builds the
            same architecture without downloading weights (e.g. before
            loading a trained state dict, or in tests).

    Returns:
        A zero-argument callable returning a fresh
        :class:`torch.nn.Module`. The returned module's ``forward``
        emits raw logits of shape ``(B, num_classes)``.
    """

    def factory() -> nn.Module:
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = resnet18(weights=weights)
        in_features = int(model.fc.in_features)
        model.fc = nn.Linear(in_features, int(num_classes))
        return model

    return factory


def _data_root_from_config(dataset_config: dict[str, Any]) -> Path:
    """Resolve the on-disk parent directory the loader expects.

    The DCIC loader classes expect ``root`` to be the parent directory
    of ``<DatasetName>/`` (e.g. ``data/`` for ``Plankton``). The
    dataset config's ``loader_kwargs.root`` follows that convention.
    """
    raw = dataset_config.get("loader_kwargs", {}).get("root")
    if not raw:
        msg = (
            "DCIC dataset config is missing the required "
            "'loader_kwargs.root' field (parent dir of <DatasetName>/)."
        )
        raise KeyError(msg)
    return Path(raw)


def _dataset_name_from_config(dataset_config: dict[str, Any]) -> str:
    """Read the DCIC class name from the dataset config.

    The pipeline's ``dataset_config['name']`` is a lowercase name (e.g.
    ``"plankton"``); the loader lookup uses the DCIC dataset name (e.g.
    ``"Plankton"``, ``"Treeversity#1"``), which the config carries in
    ``loader.dcic_name``.
    """
    loader_block = dataset_config.get("loader", {}) or {}
    dcic_name = loader_block.get("dcic_name")
    if not dcic_name:
        msg = (
            "DCIC dataset config is missing the required "
            "'loader.dcic_name' field (canonical DCIC name, e.g. 'Plankton', "
            "'Treeversity#1'). The pipeline's lower-case 'name' field is "
            "for run-id and config dispatch only."
        )
        raise KeyError(msg)
    if dcic_name not in DCIC_LOADERS:
        msg = (
            f"unknown DCIC dataset {dcic_name!r}; expected one of "
            f"{sorted(DCIC_LOADERS)!r}."
        )
        raise KeyError(msg)
    return str(dcic_name)


__all__ = [
    "DCIC_LOADERS",
    "DCIC_NUM_FOLDS",
    "build_full_train_provider",
    "build_test_provider",
    "build_train_val_providers",
    "build_transform",
    "fold_indices",
    "make_resnet18_factory",
    "pick_test_fold",
    "split_test_train_indices",
    "split_train_val_indices",
]
