"""Subclass of ``torchvision.datasets.CIFAR10`` without the MD5 checks.

The CIFAR-10 pickles are built from raw PNGs by
``experiments/epistemic_eval/scripts/build_canonical_cifar10_pickles.py``
in the layout of the official CIFAR-10 archive. They hold the same
image data, but their bytes differ from the official pickles, so
torchvision's hard-coded MD5 checksums reject them.

:class:`CIFAR10NoMD5` overrides ``_check_integrity`` to check only that
the expected files exist on disk, and download is disabled. It is used
in place of ``torchvision.datasets.CIFAR10`` (e.g. by
``train_classifier``).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import torchvision


class CIFAR10NoMD5(torchvision.datasets.CIFAR10):
    """Drop-in for :class:`torchvision.datasets.CIFAR10` without MD5 verification.

    The pickled batches under ``<root>/cifar-10-batches-py/`` must
    follow the canonical layout (str-keyed dicts with ``"data"``,
    ``"labels"``, ``"filenames"``, ``"batch_label"``); see the
    docstring of
    ``experiments.epistemic_eval.scripts.build_canonical_cifar10_pickles``.

    The test-set order is the official CIFAR-10 order (the indexing of
    ``cifar10h-counts.npy``); the train-set order is deterministic but
    differs from the official one, which does not matter because
    training shuffles.
    """

    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        transform: Any = None,
        target_transform: Any = None,
        download: bool = False,
    ) -> None:
        if download:
            msg = (
                "CIFAR10NoMD5 does not support download=True; the canonical "
                "tarball is unreliable. Run "
                "experiments/epistemic_eval/scripts/build_canonical_cifar10_pickles.py "
                "to materialise the pickles from raw PNGs first."
            )
            raise ValueError(msg)
        super().__init__(
            root=str(root),
            train=train,
            transform=transform,
            target_transform=target_transform,
            download=False,
        )

    def _check_integrity(self) -> bool:
        # Check only that the expected files exist; the official MD5s
        # do not apply because these pickles differ byte-wise from the
        # official archive while encoding the same image data.
        base = Path(self.root) / self.base_folder
        expected = [name for name, _md5 in (self.train_list + self.test_list)]
        expected.append(self.meta["filename"])
        return all((base / f).is_file() for f in expected)

    def _load_meta(self) -> None:
        # Same as the parent's :meth:`_load_meta` but without
        # ``check_integrity`` against the official meta MD5.
        path = os.path.join(self.root, self.base_folder, self.meta["filename"])
        if not Path(path).is_file():
            msg = f"meta file missing at {path}; run build_canonical_cifar10_pickles.py."
            raise FileNotFoundError(msg)
        with open(path, "rb") as infile:
            data = pickle.load(infile, encoding="latin1")
            self.classes = data[self.meta["key"]]
        self.class_to_idx = {_class: i for i, _class in enumerate(self.classes)}
