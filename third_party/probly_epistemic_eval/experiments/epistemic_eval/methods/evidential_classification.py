"""Evidential classification wrapper for the epistemic-eval pipeline.

Follows :mod:`mc_dropout` and :mod:`ensemble`, with two differences:

* The base classifier is wrapped with
  :func:`probly.method.evidential.classification.evidential_classification`,
  so the model outputs Dirichlet concentration parameters
  ``alpha = softplus(logit) + 1`` instead of raw logits.
* Training uses a soft-label evidential cross-entropy loss (see
  :func:`_evidential_ce_soft`), because probly's
  ``evidential_ce_loss`` takes integer targets and the data providers
  yield ``(B, K)`` soft-label rows.

Cache schema (``output_schema: "evidential_alpha"``):

* ``alpha`` of shape ``(N, K)``: Dirichlet concentration parameters.
* ``evidence`` of shape ``(N,)``: per-point ``alpha_0 - K`` (the sum of
  ``softplus(logit)``).

Reproducibility: torch is seeded by :func:`_base.setup_determinism` at
the top of :func:`fit` and :func:`extract`. On GPU, CUDA kernels with
atomic operations can make ``alpha`` differ slightly between repeated
runs; bit-identical results hold only on CPU.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from probly.method.evidential.classification import evidential_classification
from probly.predictor import LogitClassifier

from ._base import (
    FeatureProvider,
    build_optimizer,
    setup_determinism,
    train_with_val_tracking,
)


@dataclass
class EvidentialClassificationHandle:
    """Per-run state produced by :func:`fit`.

    Attributes:
        state_dict: Trained weights of the evidential-wrapped model
            (CPU tensors). The appended ``Softplus`` and ``+1``
            modules have no parameters.
        head_factory_args: Args for the head factory in
            ``linear_probe`` mode; ``None`` in ``full_network``
            mode.
        method_config: Resolved method config dict.
        dataset_config: Resolved dataset config dict.
        seed: Root seed for this run.
    """

    state_dict: dict[str, torch.Tensor] = field(default_factory=dict)
    head_factory_args: dict[str, Any] | None = None
    method_config: dict[str, Any] = field(default_factory=dict)
    dataset_config: dict[str, Any] = field(default_factory=dict)
    seed: int = 0


def _required(config: dict[str, Any], key: str) -> Any:  # noqa: ANN401
    """Read ``key`` from ``config``; raise ``KeyError`` if it is missing."""
    if key not in config:
        msg = f"missing required config key '{key}'"
        raise KeyError(msg)
    return config[key]


def _evidential_ce_soft(alphas: torch.Tensor, y_soft: torch.Tensor) -> torch.Tensor:
    """Soft-label evidential cross-entropy (Sensoy et al. 2018, Bayes-risk form).

    Computes the per-batch loss

        loss = E_{y ~ y_soft}[ digamma(alpha_0) - digamma(alpha_y) ]
             = digamma(alpha_0) - sum_k y_soft[k] * digamma(alpha[k])

    where ``alpha_0 = sum_k alpha[k]``. This extends the hard-label
    evidential cross-entropy of Sensoy et al. (2018) (probly's
    ``evidential_ce_loss``) to soft labels and reduces to it when
    ``y_soft`` is one-hot. KL-style generalizations such as
    ``KL(y_soft || p_hat)`` with ``p_hat = alpha / alpha_0`` are not
    used.

    Reference: Sensoy, Kaplan, Kandemir, "Evidential Deep Learning to
    Quantify Classification Uncertainty," NeurIPS 2018,
    https://arxiv.org/abs/1806.01768.

    Args:
        alphas: ``(B, K)`` Dirichlet concentration parameters
            (strictly positive). probly's evidential wrapper outputs
            ``softplus(logit) + 1``, so this holds by construction.
        y_soft: ``(B, K)`` soft labels in ``[0, 1]`` summing to 1
            along the class axis. The full-network and linear-probe
            providers both yield this format.

    Returns:
        Scalar loss (mean over the batch).
    """
    alpha0 = alphas.sum(dim=1, keepdim=True)
    per_sample = (
        torch.digamma(alpha0).squeeze(1) - (y_soft * torch.digamma(alphas)).sum(dim=1)
    )
    return per_sample.mean()


def _evidential_compute_loss(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Forward-pass closure for :func:`_base.train_with_val_tracking`."""
    return _evidential_ce_soft(model(x), y)


def _train_evidential_model(
    model: nn.Module,
    data_provider: FeatureProvider,
    method_config: dict[str, Any],
    seed: int,
    *,
    val_provider: FeatureProvider | None = None,
) -> nn.Module:
    """Train an evidential-classification model with soft-label evidential CE.

    Reads ``optimizer`` (default ``"sgd"``), ``epochs``, ``lr``,
    ``weight_decay``, ``momentum`` and ``nesterov`` from
    ``method_config``.

    Runs on GPU when one is available, otherwise on CPU. Uses
    :func:`_base.train_with_val_tracking`, so when ``val_provider`` is
    given the model state from the epoch with the lowest validation
    loss is restored before returning. Without ``val_provider`` the
    final-epoch state is returned (for paths without a held-out split).

    Optimization recipe: the optimizer from :func:`_base.build_optimizer`
    (SGD with momentum by default) and a cosine learning-rate schedule,
    the same recipe as the other from-scratch UQ methods so that the
    methods are trained alike. Sensoy et al. (2018) train with Adam;
    the soft-label evidential cross-entropy in
    :func:`_evidential_ce_soft` is also well-posed under SGD.
    """
    setup_determinism(seed)
    epochs = int(method_config.get("epochs", 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    optimizer = build_optimizer(
        model,
        optimizer_name=str(method_config.get("optimizer", "sgd")).lower(),
        lr=float(method_config.get("lr", 1.0e-3)),
        momentum=float(method_config.get("momentum", 0.9)),
        weight_decay=float(method_config.get("weight_decay", 0.0)),
        nesterov=bool(method_config.get("nesterov", False)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1)
    )
    return train_with_val_tracking(
        model,
        data_provider,
        val_provider,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=epochs,
        compute_loss=_evidential_compute_loss,
    )


def fit(
    method_config: dict[str, Any],
    dataset_config: dict[str, Any],
    data_provider: FeatureProvider,
    model_factory: Callable[[], nn.Module],
    seed: int,
    *,
    val_data_provider: FeatureProvider | None = None,
) -> EvidentialClassificationHandle:
    """Train an evidential-classification model and return its handle.

    Steps:

    1. Build a fresh base model from ``model_factory``.
    2. Register it as a :class:`probly.predictor.LogitClassifier` so
       probly's transform dispatcher accepts it.
    3. Wrap it with :func:`probly.method.evidential.classification.evidential_classification`
       which appends ``Softplus`` and ``+ 1`` so the model outputs
       Dirichlet ``alpha``.
    4. Train with :func:`_train_evidential_model`.

    Args:
        method_config: Resolved method config dict. Reads the
            training keys of :func:`_train_evidential_model` and
            (optionally) ``head_factory_args``.
        dataset_config: Resolved dataset config dict.
        data_provider: Training data provider yielding
            ``(images_or_features, soft_labels)`` batches.
        model_factory: Zero-argument callable returning a fresh
            base model.
        seed: Root seed for this run.
        val_data_provider: Optional validation provider; when given,
            the state with the lowest validation loss is kept.

    Returns:
        The trained :class:`EvidentialClassificationHandle`.
    """
    base_model = model_factory()
    LogitClassifier.register_instance(base_model)
    model: nn.Module = evidential_classification(base_model)  # ty:ignore[invalid-argument-type]
    trained = _train_evidential_model(
        model,
        data_provider,
        method_config,
        seed,
        val_provider=val_data_provider,
    )
    head_factory_args = method_config.get("head_factory_args")
    return EvidentialClassificationHandle(
        state_dict={k: v.detach().cpu() for k, v in trained.state_dict().items()},
        head_factory_args=dict(head_factory_args) if head_factory_args is not None else None,
        method_config=dict(method_config),
        dataset_config=dict(dataset_config),
        seed=int(seed),
    )


def save(handle: EvidentialClassificationHandle, path: Path) -> None:
    """Persist a handle to ``path`` via ``torch.save``.

    Args:
        handle: The handle to save.
        path: Destination file (parent directory must exist).
    """
    torch.save(asdict(handle), path)


def load(path: Path) -> EvidentialClassificationHandle:
    """Reload a handle previously written by :func:`save`."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return EvidentialClassificationHandle(**blob)


def extract(
    handle: EvidentialClassificationHandle,
    data_provider: FeatureProvider,
    n_samples: int | None = None,  # noqa: ARG001
    *,
    model_factory: Callable[[], nn.Module],
) -> dict[str, np.ndarray]:
    """Run the forward pass on test data and return the arrays to cache.

    Returns:
        Dict with::

            "alpha":    (N, K) float32 Dirichlet concentration parameters.
            "evidence": (N,)   float32 per-point alpha_0 - K scalar.
            "indices":  (N,)   int64   per-row dataset index for traceability.

    The ``n_samples`` argument is ignored (Evidential is single-pass);
    it is part of the signature for symmetry with :mod:`mc_dropout`.
    """
    setup_determinism(handle.seed)
    base_model = model_factory()
    LogitClassifier.register_instance(base_model)
    model: nn.Module = evidential_classification(base_model)  # ty:ignore[invalid-argument-type]
    model.load_state_dict(handle.state_dict)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    n = data_provider.n_samples
    k = data_provider.n_classes
    alpha_out = np.zeros((n, k), dtype=np.float32)

    with torch.no_grad():
        offset = 0
        for x, _ in data_provider:
            x = x.to(device, non_blocking=True)
            alphas = model(x).detach().cpu().to(torch.float32).numpy()
            bsz = alphas.shape[0]
            alpha_out[offset : offset + bsz, :] = alphas
            offset += bsz
    evidence_out = alpha_out.sum(axis=1) - float(k)
    return {
        "alpha": alpha_out,
        "evidence": evidence_out.astype(np.float32, copy=False),
        "indices": data_provider.indices.astype(np.int64, copy=False),
    }


__all__ = ["EvidentialClassificationHandle", "extract", "fit", "load", "save"]
