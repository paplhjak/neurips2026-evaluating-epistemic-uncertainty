"""Training on the annotator distribution for the benchmark-native DCIC methods (dcic_bench.py --train-labels soft).

Imported by dcic_bench.py, which calls install() before each fit. The targets are the normalized annotator vote
histograms q (float32, shape (B, K), rows sum to 1), the same rows the epistemic-eval fork trains its own methods on.
The benchmark checkout ($EUEVAL_PROBLY_BENCH) is not modified: install() rebinds, inside the current process only,
the five benchmark names that cannot take a float (B, K) target, plus PostNet's class-count hook. Every replacement
passes integer targets to the original code and reduces to the original loss for one-hot q (equal up to float32
summation order).

  name rebound                          why                                  soft generalization
  train_funcs._accuracy                 argmax(1) == (B, K) target breaks    accuracy against argmax q
                                        (all nine validators; logged only)
  train_funcs.postnet_loss              alpha[idx, y] needs int y            sum_k q_k (psi(a0) - psi(a_k));
                                        (PostNet, NatPN train + val)         Dirichlet entropy term unchanged
  train.train_epoch (HetNet only)       F.nll_loss needs int y (samples>1)   -sum_k q_k log mean_s softmax_k
  train.train_epoch_batchensemble       targets.repeat(E) fails on 2-D       targets.repeat(E, 1), member-major
  train.validate_batchensemble          same                                 same
  builders._class_counts (PostNet)      counts DCIC.targets = majority ints  N_c = sum_i q_ic over train rows

Unchanged, because nn.CrossEntropyLoss and F.cross_entropy accept probability targets: SNGP, MC-Dropout,
DropConnect, SubEnsemble (warm-up and cached-feature heads), the MFVI-BNN ELBO data term (ELBOLoss),
the BatchEnsemble criterion itself, and every cross-entropy validator once _accuracy is patched.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.amp import autocast

_ORIG: dict[str, Any] = {}  # true benchmark originals, captured once (install() may run once per fit)


def is_soft(targets: torch.Tensor) -> bool:
    """(B, K) floating targets = soft; (B,) integer targets = majority labels."""
    return targets.ndim == 2 and torch.is_floating_point(targets)


def tile_targets(targets: torch.Tensor, num_members: int) -> torch.Tensor:
    """Member-major tiling, the order of probly's tile_inputs (torch.tile over the batch axis)."""
    return targets.repeat(num_members) if targets.ndim == 1 else targets.repeat(num_members, 1)


def soft_class_counts(soft: np.ndarray, rows: np.ndarray) -> list[float]:
    """PostNet certainty budget under soft labels: N_c = sum of q_ic over the training rows."""
    return np.asarray(soft, dtype=np.float64)[np.asarray(rows, dtype=np.int64)].sum(axis=0).tolist()


def _step(model: nn.Module, loss: torch.Tensor, optimizer, grad_clip_norm, scaler) -> None:
    """Backward / clip / step, verbatim from the benchmark step functions (train_funcs.py L162-172)."""
    if scaler is not None:
        scaler.scale(loss).backward()
        if grad_clip_norm is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        if grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        optimizer.step()


def make_accuracy(orig_accuracy):
    def _accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> float:
        return orig_accuracy(outputs, targets.argmax(1) if is_soft(targets) else targets)
    return _accuracy


def make_postnet_loss(orig_postnet_loss):
    def postnet_loss(alpha: torch.Tensor, y: torch.Tensor, entropy_weight: float = 1e-5,
                     reduction: str = "sum") -> torch.Tensor:
        if not is_soft(y):
            return orig_postnet_loss(alpha, y, entropy_weight=entropy_weight, reduction=reduction)
        q = y.to(alpha.dtype)
        alpha0 = alpha.sum(dim=1)
        cross_entropy = (q * (torch.special.digamma(alpha0).unsqueeze(1) - torch.special.digamma(alpha))).sum(dim=1)
        entropy = torch.distributions.Dirichlet(alpha).entropy()
        per_sample = cross_entropy - entropy_weight * entropy
        if reduction == "mean":
            return per_sample.mean()
        if reduction == "sum":
            return per_sample.sum()
        raise ValueError(f"unknown reduction {reduction!r}")
    return postnet_loss


def make_train_epoch(orig_train_epoch, het_layer_cls):
    """train.train_epoch replacement: HetNet models get the soft step, everything else the original dispatch."""

    def train_epoch_het_net_soft(model, inputs, targets, optimizer, grad_clip_norm=None, amp_enabled=False,
                                 scaler=None, samples: int = 1, **kwargs):  # noqa: ARG001
        # train_funcs.py L209-250 with only the samples > 1 loss generalized
        het_layers = [m for m in model.modules() if isinstance(m, het_layer_cls)]
        for layer in het_layers:
            layer.training_samples = samples
        try:
            optimizer.zero_grad()
            with autocast(inputs.device.type, enabled=amp_enabled):
                output = model(inputs)  # samples > 1: log mean_s softmax, (B, K), float32 under AMP
                if samples == 1:
                    loss = F.cross_entropy(output, targets)
                elif is_soft(targets):
                    # zero-vote classes contribute 0 even if their log mean softmax underflows to -inf
                    loss = -torch.where(targets > 0, targets * output, torch.zeros_like(output)).sum(dim=-1).mean()
                else:
                    loss = F.nll_loss(output, targets)
            _step(model, loss, optimizer, grad_clip_norm, scaler)
        finally:
            for layer in het_layers:
                layer.training_samples = 1
        return loss.item()

    def train_epoch(model, inputs, targets, optimizer, **kwargs):
        if any(isinstance(m, het_layer_cls) for m in model.modules()):
            return train_epoch_het_net_soft(model, inputs, targets, optimizer, **kwargs)
        return orig_train_epoch(model, inputs, targets, optimizer, **kwargs)

    return train_epoch


def make_batchensemble_fns(tile_inputs, get_supervised_criterion, accuracy):
    def train_epoch_batchensemble(model, inputs, targets, optimizer, grad_clip_norm=None, amp_enabled=False,
                                  scaler=None, supervised_loss=None, **kwargs):  # noqa: ARG001
        # train_funcs.py L136-173 with the target tiling generalized
        num_members = int(model.num_members)
        criterion = get_supervised_criterion(supervised_loss)
        optimizer.zero_grad()
        with autocast(inputs.device.type, enabled=amp_enabled):
            inputs_tiled = tile_inputs(inputs, num_members)
            outputs = model(inputs_tiled)  # [E*B, K]
            loss = criterion(outputs, tile_targets(targets, num_members))
        _step(model, loss, optimizer, grad_clip_norm, scaler)
        return loss.item()

    @torch.no_grad()
    def validate_batchensemble(model, val_loader, device, amp_enabled=False, **kwargs):  # noqa: ARG001
        # train_funcs.py L665-690 with the target tiling generalized
        num_members = int(model.num_members)
        criterion = nn.CrossEntropyLoss()
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        num_instances = 0
        for inputs_, targets_ in val_loader:
            inputs, targets = inputs_.to(device), targets_.to(device)
            with autocast(device.type, enabled=amp_enabled):
                inputs_tiled = tile_inputs(inputs, num_members)
                outputs = model(inputs_tiled)
                val_loss += criterion(outputs, tile_targets(targets, num_members)).item()
                ensemble_probs = F.softmax(outputs.view(num_members, -1, outputs.shape[-1]), dim=-1).mean(dim=0)
                val_acc += accuracy(ensemble_probs, targets) * inputs.shape[0]
                num_instances += inputs.shape[0]
        return {"loss": val_loss / len(val_loader), "acc": val_acc / num_instances}

    return train_epoch_batchensemble, validate_batchensemble


def install(bench_train, bench_tf, bench_builders, class_counts: list[float] | None = None) -> None:
    """Rebind the benchmark names listed in the module docstring (this process only; idempotent)."""
    from probly.layers.torch import HeteroscedasticLayer  # noqa: PLC0415
    from probly.transformation.batchensemble.torch import tile_inputs  # noqa: PLC0415

    if not _ORIG:
        _ORIG.update(accuracy=bench_tf._accuracy, postnet_loss=bench_tf.postnet_loss,
                     train_epoch=bench_train.train_epoch, class_counts=bench_builders._class_counts)
    accuracy = make_accuracy(_ORIG["accuracy"])
    bench_tf._accuracy = accuracy
    bench_tf.postnet_loss = make_postnet_loss(_ORIG["postnet_loss"])
    bench_train.train_epoch = make_train_epoch(_ORIG["train_epoch"], HeteroscedasticLayer)
    bench_train.train_epoch_batchensemble, bench_train.validate_batchensemble = make_batchensemble_fns(
        tile_inputs, bench_tf._get_supervised_criterion, accuracy)
    if class_counts is None:
        bench_builders._class_counts = _ORIG["class_counts"]
        return
    counts = [float(c) for c in class_counts]

    def _class_counts(_loader, num_classes: int) -> list[float]:
        if len(counts) != num_classes:
            raise ValueError(f"soft class counts have {len(counts)} entries, expected {num_classes}")
        return counts

    bench_builders._class_counts = _class_counts
