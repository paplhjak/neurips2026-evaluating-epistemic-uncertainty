"""MC-Dropout wrapper for the epistemic-eval pipeline.

Two modes:

* ``linear_probe`` (APPA-REAL): ``model_factory`` returns a fresh
  :class:`probly.method.head.MlpHead` whose dropout layer is part of
  the architecture; the head is trained here with AdamW and soft-label
  cross-entropy.
* ``full_network`` (CIFAR-10H, DCIC): ``model_factory`` returns a base
  classifier (e.g. a ``ResNet18``), and
  :func:`probly.method.dropout.dropout` inserts dropout layers before
  the ``nn.Linear`` layers. In this mode the pipeline
  (``fit_uncertainty``) passes a factory that loads the classifier
  trained by ``train_classifier`` and sets ``epochs`` to 0, so no
  further training happens here.

At extraction time only the dropout modules are switched to train mode
(see :func:`_set_dropout_train_mode`), and ``S`` stochastic forward
passes are cached as raw pre-softmax logits
(``output_schema: "logits_nks"``). The wrapper does not use probly's
:class:`Sampler`, which converts logits to a
:class:`CategoricalDistribution`.

Reproducibility: the dropout masks are drawn from PyTorch's global RNG,
which is seeded once at the top of :func:`fit` and :func:`extract` via
:func:`_base.setup_determinism`; all ``S`` passes follow from that
seed. On GPU, CUDA kernels with atomic operations can make logits
differ slightly between repeated runs; bit-identical results hold only
on CPU with deterministic algorithms enabled.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from probly.method.dropout import dropout

from ._base import FeatureProvider, setup_determinism


@dataclass
class McDropoutHandle:
    """Per-run state produced by :func:`fit`.

    Attributes:
        state_dict: Trained weights (CPU tensors).
        head_factory_args: Args passed to the head factory in
            ``linear_probe`` mode; ``None`` in ``full_network`` mode
            (the caller reconstructs the architecture from
            ``dataset_config['classifier']``).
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
    """Read ``key`` from ``config``; raise ``KeyError`` if it is missing.

    A missing required key fails with a clear message instead of
    falling back to a default.
    """
    if key not in config:
        msg = f"missing required config key '{key}'"
        raise KeyError(msg)
    return config[key]


def _train_mc_dropout_model(
    model: nn.Module,
    data_provider: FeatureProvider,
    method_config: dict[str, Any],
    seed: int,
) -> nn.Module:
    """Train a single classifier with cross-entropy on soft labels.

    Uses AdamW with a constant learning rate. Reads ``epochs``, ``lr``
    and ``weight_decay`` from ``method_config``; dataset-level
    overrides (``training.method_overrides``) are merged into
    ``method_config`` by the caller.

    Per-epoch progress is printed to stdout in the format
    ``epoch <e>/<E>: train_loss=<float>``, as in the other UQ wrappers.
    With ``epochs == 0`` (the full-network path, which reuses a trained
    classifier) the loop does not run.
    """
    setup_determinism(seed)
    epochs = int(method_config.get("epochs", 1))
    lr = float(method_config.get("lr", 1.0e-3))
    weight_decay = float(method_config.get("weight_decay", 0.0))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        for x, y in data_provider:
            logits = model(x)
            # Cross-entropy on soft targets (equal to the KL divergence
            # up to the target entropy); also the training loss of the
            # APPA-REAL age head.
            log_probs = torch.log_softmax(logits, dim=1)
            loss = -(y * log_probs).sum(dim=1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().item())
            n_batches += 1
        train_loss = epoch_loss / max(n_batches, 1)
        print(
            f"epoch {epoch + 1}/{epochs}: train_loss={train_loss:.4f}",
            flush=True,
        )
    return model


def fit(
    method_config: dict[str, Any],
    dataset_config: dict[str, Any],
    data_provider: FeatureProvider,
    model_factory: Callable[[], nn.Module],
    seed: int,
    *,
    val_data_provider: FeatureProvider | None = None,  # noqa: ARG001
) -> McDropoutHandle:
    """Train a single classifier with dropout active.

    For ``linear_probe`` mode, ``model_factory`` returns an
    :class:`MlpHead` with its dropout probability set by the method
    config; the Dropout module is part of the head architecture, so it
    takes part in MC-Dropout at inference without further changes.

    For ``full_network`` mode, ``model_factory`` returns a base
    classifier (e.g. a ``ResNet18``), and
    :func:`probly.method.dropout.dropout` inserts ``nn.Dropout`` with
    ``classifier_dropout_p`` before every ``nn.Linear`` that is not the
    first layer of the model.

    Sets ``torch.manual_seed`` and
    ``torch.use_deterministic_algorithms`` via
    :func:`_base.setup_determinism`. Returns a handle suitable for
    :func:`save` / :func:`load` and :func:`extract`.

    Args:
        method_config: Resolved method config dict.
        dataset_config: Resolved dataset config dict.
        data_provider: Training data provider (image or feature mode).
        model_factory: Zero-argument callable returning a fresh
            :class:`torch.nn.Module`. The factory is responsible for
            architecture; ``fit`` only handles training.
        seed: Root seed for this run.
        val_data_provider: Ignored; accepted for API symmetry with the
            other wrappers.

    Returns:
        The trained :class:`McDropoutHandle`.
    """
    base_model = model_factory()
    if data_provider.mode == "full_network":
        # probly's dropout transformation prepends nn.Dropout before
        # every nn.Linear in the model; ``is_first_layer`` skips a
        # Linear that is the model's first layer.
        p = float(_required(method_config, "classifier_dropout_p"))
        model: nn.Module = dropout(base_model, p=p)  # ty:ignore[invalid-argument-type]
    else:
        # linear-probe: dropout is already part of MlpHead's architecture.
        model = base_model
    trained = _train_mc_dropout_model(model, data_provider, method_config, seed)
    head_factory_args = method_config.get("head_factory_args")
    return McDropoutHandle(
        state_dict={k: v.detach().cpu() for k, v in trained.state_dict().items()},
        head_factory_args=dict(head_factory_args) if head_factory_args is not None else None,
        method_config=dict(method_config),
        dataset_config=dict(dataset_config),
        seed=int(seed),
    )


def save(handle: McDropoutHandle, path: Path) -> None:
    """Persist a handle to ``path`` via ``torch.save``.

    Args:
        handle: The handle to save.
        path: Destination file (parent directory must exist).
    """
    torch.save(asdict(handle), path)


def load(path: Path) -> McDropoutHandle:
    """Reload a handle previously written by :func:`save`.

    Args:
        path: Source file produced by :func:`save`.

    Returns:
        The reconstructed :class:`McDropoutHandle`.
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return McDropoutHandle(**blob)


def _set_dropout_train_mode(model: nn.Module) -> None:
    """Activate dropout at inference; keep BatchNorm running statistics fixed.

    Inference is stochastic through dropout only, not through
    batch-norm statistics: only Dropout-family modules are put in
    ``train`` mode, and all other modules stay in ``eval`` mode.
    """
    model.eval()
    dropout_types = (
        nn.Dropout,
        nn.Dropout1d,
        nn.Dropout2d,
        nn.Dropout3d,
        nn.AlphaDropout,
        nn.FeatureAlphaDropout,
    )
    for module in model.modules():
        if isinstance(module, dropout_types):
            module.train()


def extract(
    handle: McDropoutHandle,
    data_provider: FeatureProvider,
    n_samples: int,
    *,
    model_factory: Callable[[], nn.Module],
) -> dict[str, np.ndarray]:
    """Run ``S = n_samples`` forward passes with dropout active.

    Returns a dict with::

        {"logits": np.ndarray of shape (N, K, S) float32,
         "indices": np.ndarray of shape (N,) int64}

    The forward passes run here rather than through probly's
    :class:`Sampler`, which converts logits to a
    :class:`CategoricalDistribution` via
    ``create_categorical_distribution_from_logits``. Caching the raw
    pre-softmax logits gives the loss-specific decompositions an
    ``(N, K, S)`` array that they interpret themselves.

    Args:
        handle: A trained handle produced by :func:`fit`.
        data_provider: Data provider for the test split.
        n_samples: ``S``, the number of stochastic forward passes.
        model_factory: Zero-argument callable returning the same
            architecture as ``fit`` used. For ``full_network`` mode,
            :func:`probly.method.dropout.dropout` is applied again so
            that the architecture matches the saved ``state_dict``.

    Returns:
        Dict with ``"logits"`` (``(N, K, S)`` float32) and
        ``"indices"`` (``(N,)`` int64).
    """
    setup_determinism(handle.seed)
    base_model = model_factory()
    if handle.dataset_config.get("extraction_mode") == "full_network":
        # Same transformation as in fit().
        p = float(_required(handle.method_config, "classifier_dropout_p"))
        model: nn.Module = dropout(base_model, p=p)  # ty:ignore[invalid-argument-type]
    else:
        model = base_model
    model.load_state_dict(handle.state_dict)
    _set_dropout_train_mode(model)

    # Inference runs on GPU when one is available, otherwise on CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    _set_dropout_train_mode(model)  # applied again after the device move

    n = data_provider.n_samples
    k = data_provider.n_classes
    logits_out = np.zeros((n, k, n_samples), dtype=np.float32)

    # The forward passes run here instead of through probly's Sampler,
    # which converts logits to a CategoricalDistribution; the cache
    # keeps raw pre-softmax logits (see the docstring).
    with torch.no_grad():
        for s in range(n_samples):
            offset = 0
            for x, _ in data_provider:
                x = x.to(device, non_blocking=True)
                out = model(x).detach().cpu().to(torch.float32).numpy()
                bsz = out.shape[0]
                logits_out[offset : offset + bsz, :, s] = out
                offset += bsz
    return {
        "logits": logits_out,
        "indices": data_provider.indices.astype(np.int64, copy=False),
    }


__all__ = ["McDropoutHandle", "extract", "fit", "load", "save"]
