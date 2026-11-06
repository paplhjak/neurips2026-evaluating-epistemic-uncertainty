"""Tests that ``configs/methods/ensemble.yaml`` declares an explicit training budget.

:func:`experiments.epistemic_eval.methods.ensemble._train_member`
falls back to ``epochs = 1`` when the method config has no ``epochs``
field, which would train each member for a single pass over the
training data. The ensemble config therefore declares the full
per-member settings.

The tests read the ensemble config, run ``ensemble.fit()`` with
``_train_member`` replaced by a recorder that captures the
``method_config`` it receives, and check that every one of the
``n_members`` calls sees ``epochs == 200``, ``lr == 0.1``,
``momentum == 0.9``, ``nesterov == False`` and
``weight_decay == 5e-4``.

No actual training runs; the tests check that the config values
reach the wrapper.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import yaml  # noqa: E402

from experiments.epistemic_eval.methods import ensemble as ens_module  # noqa: E402
from experiments.epistemic_eval.methods._base import FeatureProvider  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ENSEMBLE_CFG = (
    _REPO_ROOT
    / "experiments"
    / "epistemic_eval"
    / "configs"
    / "methods"
    / "ensemble.yaml"
)


def _make_provider() -> FeatureProvider:
    """Small synthetic provider; no training takes place."""
    x = torch.zeros(2, 4, dtype=torch.float32)
    y = torch.zeros(2, 3, dtype=torch.float32)
    y[:, 0] = 1.0
    return FeatureProvider(
        batches=[(x, y)],
        mode="linear_probe",
        feature_dim=4,
        n_classes=3,
        indices=np.arange(2, dtype=np.int64),
    )


def _factory() -> torch.nn.Module:
    return torch.nn.Linear(4, 3)


def test_production_ensemble_yaml_declares_locked_sgd_recipe() -> None:
    """The ensemble config carries the keys that ``_train_member`` reads.

    The per-member settings are SGD with a cosine schedule, the same
    as for the CIFAR-10H base classifier, so that the ensemble members
    are trained like the other methods.
    """
    cfg = yaml.safe_load(_ENSEMBLE_CFG.read_text())
    # The wrapper reads these five keys in _train_member.
    for key in ("epochs", "lr", "momentum", "nesterov", "weight_decay"):
        assert key in cfg, (key, cfg)
    # Training budget; the same as for the base classifier, evidential and DDU.
    assert int(cfg["epochs"]) == 200
    assert float(cfg["lr"]) == pytest.approx(0.1)
    assert float(cfg["momentum"]) == pytest.approx(0.9)
    assert bool(cfg["nesterov"]) is False
    assert float(cfg["weight_decay"]) == pytest.approx(5.0e-4)
    # ``schedule`` is informational only (the wrapper always uses
    # CosineAnnealingLR), but it is checked so that the config states
    # the schedule correctly.
    assert cfg.get("schedule") == "cosine"


def test_fit_threads_config_to_train_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``fit()`` calls ``_train_member`` once per member with the configured budget.

    ``_train_member`` is monkeypatched with a recorder, which checks
    that the configured values (not the ``epochs=1`` default) reach
    each call.
    """
    cfg = yaml.safe_load(_ENSEMBLE_CFG.read_text())
    n_members = int(cfg["n_members"])

    received: list[dict[str, Any]] = []

    def _recorder(
        model: torch.nn.Module,
        data_provider: FeatureProvider,  # noqa: ARG001
        method_config: dict[str, Any],
        seed: int,
        *,
        val_provider: FeatureProvider | None = None,  # noqa: ARG001
        member_idx: int = 0,
        n_members: int = 1,
    ) -> torch.nn.Module:
        received.append(
            {
                "epochs": int(method_config.get("epochs", 1)),
                "lr": float(method_config.get("lr", 1.0e-3)),
                "momentum": float(method_config.get("momentum", 0.9)),
                "nesterov": bool(method_config.get("nesterov", False)),
                "weight_decay": float(method_config.get("weight_decay", 0.0)),
                "seed": int(seed),
                "member_idx": int(member_idx),
                "n_members": int(n_members),
            }
        )
        return model

    monkeypatch.setattr(ens_module, "_train_member", _recorder)

    handle = ens_module.fit(
        method_config=cfg,
        dataset_config={"name": "synthetic", "extraction_mode": "linear_probe"},
        data_provider=_make_provider(),
        model_factory=_factory,
        seed=0,
    )
    assert len(handle.state_dicts) == n_members
    assert len(received) == n_members
    for i, call in enumerate(received):
        assert call["epochs"] == 200, call
        assert call["lr"] == pytest.approx(0.1), call
        assert call["momentum"] == pytest.approx(0.9), call
        assert call["nesterov"] is False, call
        assert call["weight_decay"] == pytest.approx(5.0e-4), call
        assert call["member_idx"] == i
        assert call["n_members"] == n_members
