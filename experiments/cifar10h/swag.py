"""SWAG (SWA-Gaussian; Maddox et al. 2019, "A Simple Baseline for Bayesian Uncertainty in Deep Learning").

Tracks the SWA running mean, the running second moment and the last K deviation vectors of the flattened parameters
during the collection phase, and samples posterior weights as

    theta = mu + (1/sqrt(2)) * sigma_diag ** 0.5 * z1
               + D @ z2 / sqrt(2 * (K - 1)),        z1 ~ N(0, I_d), z2 ~ N(0, I_K)

with sigma_diag = clamp(sq_mean - mean^2, min=variance_clamp) and D the deviation matrix (columns theta_i - mean_i).
BatchNorm statistics are re-estimated for every sample with a pass over training data (`update_bn`).

Design:
- Collection operates on the flattened parameter vector; buffers (the BatchNorm running statistics) are excluded and
  recomputed at sample time.
- `collect()` uses the streaming-mean recursion of the paper, mean_{n+1} = (n * mean_n + theta) / (n + 1), and the same
  for the second moment.
- Deviations are stored after the mean update (theta - mean_{n+1}), the order of the reference implementation.
- The statistics are kept in float64 on the CPU; sampling casts back to the model dtype.
"""

from __future__ import annotations

import collections

import torch
from torch import nn


def flatten_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1).double().cpu()
                      for p in model.parameters()])


def load_flat_params(model: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[offset:offset + n].reshape(p.shape).to(p.dtype).to(p.device))
        offset += n
    if offset != flat.numel():
        raise ValueError(f"flat vector length {flat.numel()} != model params {offset}")


class SWAG:
    """Streaming SWAG posterior over a model's flattened parameters."""

    def __init__(self, n_params: int, max_rank: int = 20,
                 variance_clamp: float = 1e-30) -> None:
        self.n = 0
        self.max_rank = int(max_rank)
        self.variance_clamp = float(variance_clamp)
        self.mean = torch.zeros(n_params, dtype=torch.float64)
        self.sq_mean = torch.zeros(n_params, dtype=torch.float64)
        self.deviations: collections.deque[torch.Tensor] = collections.deque(
            maxlen=self.max_rank)

    def collect(self, model: nn.Module) -> None:
        theta = flatten_params(model)
        n = self.n
        self.mean.mul_(n / (n + 1)).add_(theta / (n + 1))
        self.sq_mean.mul_(n / (n + 1)).add_(theta.pow(2) / (n + 1))
        self.deviations.append((theta - self.mean).clone())
        self.n = n + 1

    @property
    def rank(self) -> int:
        return len(self.deviations)

    def variance(self) -> torch.Tensor:
        return torch.clamp(self.sq_mean - self.mean.pow(2), min=self.variance_clamp)

    def deviation_matrix(self) -> torch.Tensor | None:
        """(n_params, K) deviation matrix, or None below rank 2."""
        if self.rank <= 1:
            return None
        return torch.stack(list(self.deviations), dim=1)

    def sample(self, scale: float = 1.0, diag_only: bool = False,
               generator: torch.Generator | None = None,
               deviation_matrix: torch.Tensor | None = None) -> torch.Tensor:
        """Draw one flattened parameter sample (float64, CPU).

        With scale=1.0 this is Eq. 1 of the paper (the factors 1/sqrt(2) and 1/sqrt(2(K-1)) are built in). The
        reference implementation instead applies sqrt(scale) to a formula without the built-in 1/sqrt(2), so its
        `--scale 0.5` corresponds to scale=1.0 here. diag_only=True gives the paper's SWAG-Diagonal posterior
        N(mean, Sigma_diag) (no factor 1/2). A precomputed `deviation_matrix` avoids re-stacking the deque on every
        draw.
        """
        z1 = torch.randn(self.mean.numel(), dtype=torch.float64, generator=generator)
        if diag_only:
            return self.mean + scale * self.variance().sqrt() * z1
        sample = self.variance().sqrt() * z1 / (2.0 ** 0.5)
        d = deviation_matrix if deviation_matrix is not None else self.deviation_matrix()
        if d is not None:
            z2 = torch.randn(d.shape[1], dtype=torch.float64, generator=generator)
            sample = sample + d @ z2 / ((2.0 * (d.shape[1] - 1)) ** 0.5)
        return self.mean + scale * sample

    def state_dict(self) -> dict:
        return {"n": self.n, "max_rank": self.max_rank,
                "variance_clamp": self.variance_clamp,
                "mean": self.mean.clone(), "sq_mean": self.sq_mean.clone(),
                "deviations": [d.clone() for d in self.deviations]}

    @classmethod
    def from_state_dict(cls, state: dict) -> "SWAG":
        obj = cls(state["mean"].numel(), state["max_rank"], state["variance_clamp"])
        obj.n = int(state["n"])
        obj.mean = state["mean"].clone()
        obj.sq_mean = state["sq_mean"].clone()
        for d in state["deviations"]:
            obj.deviations.append(d.clone())
        return obj


@torch.no_grad()
def update_bn(model: nn.Module, loader, device) -> None:
    """Re-estimate BatchNorm running statistics for the current weights."""
    bn_layers = [m for m in model.modules()
                 if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bn_layers:
        return
    saved_momenta = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average
    model.train()
    for x, _ in loader:
        model(x.to(device, non_blocking=True))
    for m, mom in zip(bn_layers, saved_momenta):
        m.momentum = mom
    model.eval()
