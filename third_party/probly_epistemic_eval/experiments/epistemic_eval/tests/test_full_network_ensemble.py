"""Full-network Deep Ensemble built from pretrained checkpoints.

Complements :mod:`test_full_network_mc_dropout` for the ``full_network``
ensemble mode with pretrained checkpoints: the members are ``n_members``
independently trained classifiers loaded from the paths in
``ensemble_classifier_paths``, with no per-member training.

The fixture saves three ResNet18 state dicts, each initialized with a
different torch seed so that the members' weights differ, and the tests
check that:

- :func:`ensemble.fit` accepts the path list and builds an
  :class:`EnsembleHandle` with three state dicts, without training;
- :func:`ensemble.extract` returns float32 logits of shape
  ``(N, K, n_members)`` in which the members give distinct outputs;
- ``n_members > len(ensemble_classifier_paths)`` raises a ``ValueError``
  that names the number of available paths.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.epistemic_eval.methods import ensemble  # noqa: E402
from experiments.epistemic_eval.methods._base import FeatureProvider  # noqa: E402
from probly_benchmark.resnet import ResNet18  # noqa: E402


_NUM_SAMPLES = 64
_NUM_CLASSES = 10
_BATCH_SIZE = 16
_N_MEMBERS = 3


def _make_provider(seed: int = 0) -> FeatureProvider:
    g = torch.Generator().manual_seed(seed)
    images = torch.randn(_NUM_SAMPLES, 3, 32, 32, generator=g)
    classes = torch.randint(0, _NUM_CLASSES, (_NUM_SAMPLES,), generator=g)
    labels = torch.zeros(_NUM_SAMPLES, _NUM_CLASSES)
    labels[torch.arange(_NUM_SAMPLES), classes] = 1.0
    batches = [
        (images[i : i + _BATCH_SIZE], labels[i : i + _BATCH_SIZE])
        for i in range(0, _NUM_SAMPLES, _BATCH_SIZE)
    ]
    return FeatureProvider(
        batches=batches,
        mode="full_network",
        feature_dim=None,
        n_classes=_NUM_CLASSES,
        indices=np.arange(_NUM_SAMPLES, dtype=np.int64),
    )


def _save_random_resnets(tmp_path, n_members: int) -> list[str]:
    """Save ``n_members`` ResNet18 state_dicts with different seeds.

    Returns the absolute path strings of each ``classifier_<i>.pth``,
    in seed order.
    """
    paths: list[str] = []
    for i in range(n_members):
        torch.manual_seed(1000 + i)
        model = ResNet18()
        path = tmp_path / f"classifier_{i}.pth"
        torch.save(model.state_dict(), path)
        paths.append(str(path))
    return paths


def _factory():
    """Plain ResNet18 factory. ensemble.fit does not call it when loading
    pretrained checkpoints; ensemble.extract calls it to load each
    member's state_dict into a fresh module.
    """
    return ResNet18()


def test_full_network_ensemble_loads_pretrained_members(tmp_path):
    """``ensemble_classifier_paths`` yields a handle with one state_dict per member."""
    paths = _save_random_resnets(tmp_path, _N_MEMBERS)
    provider = _make_provider(seed=0)

    method_config = {"name": "ensemble", "n_members": _N_MEMBERS}
    dataset_config = {
        "name": "cifar10h_synthetic",
        "extraction_mode": "full_network",
        "ensemble_classifier_paths": paths,
        "metadata": {"num_classes": _NUM_CLASSES},
    }

    handle = ensemble.fit(
        method_config=method_config,
        dataset_config=dataset_config,
        data_provider=provider,
        model_factory=_factory,
        seed=0,
    )

    assert len(handle.state_dicts) == _N_MEMBERS
    # The members differ: the same parameter differs between two
    # state_dicts.
    a = handle.state_dicts[0]["linear.weight"]
    b = handle.state_dicts[1]["linear.weight"]
    assert not torch.equal(a, b)

    handle_path = tmp_path / "method.pth"
    ensemble.save(handle, handle_path)
    reloaded = ensemble.load(handle_path)
    assert len(reloaded.state_dicts) == _N_MEMBERS

    out = ensemble.extract(
        reloaded,
        provider,
        n_samples=None,
        model_factory=_factory,
    )

    assert out["logits"].shape == (_NUM_SAMPLES, _NUM_CLASSES, _N_MEMBERS)
    assert out["logits"].dtype == np.float32
    assert out["indices"].shape == (_NUM_SAMPLES,)
    assert np.array_equal(out["indices"], np.arange(_NUM_SAMPLES))

    # Members are independently initialized, so any two produce
    # different logits at the same input.
    assert not np.allclose(out["logits"][:, :, 0], out["logits"][:, :, 1])
    assert not np.allclose(out["logits"][:, :, 0], out["logits"][:, :, 2])


def test_full_network_ensemble_too_few_paths_raises(tmp_path):
    """``n_members > len(ensemble_classifier_paths)`` raises a ValueError.

    The message states how many paths the dataset config provides.
    """
    paths = _save_random_resnets(tmp_path, n_members=2)  # but ask for 3
    provider = _make_provider(seed=0)

    method_config = {"name": "ensemble", "n_members": 3}
    dataset_config = {
        "name": "cifar10h_synthetic",
        "extraction_mode": "full_network",
        "ensemble_classifier_paths": paths,
        "metadata": {"num_classes": _NUM_CLASSES},
    }

    with pytest.raises(ValueError, match="ensemble_classifier_paths has only 2 entries"):
        ensemble.fit(
            method_config=method_config,
            dataset_config=dataset_config,
            data_provider=provider,
            model_factory=_factory,
            seed=0,
        )
