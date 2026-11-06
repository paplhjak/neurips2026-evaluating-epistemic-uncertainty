"""Uncertainty decomposition methods.

In addition to the class-based decompositions
(:class:`SecondOrderEntropyDecomposition`,
:class:`SecondOrderZeroOneDecomposition`,
:class:`CredalSetEntropyDecomposition`), this package exposes two
loss-parametric numpy wrappers:

* :func:`decompose` consumes a sampling-based method's cached
  ``(N, K, S)`` raw class scores and returns a dict of
  ``(A_hat, E_hat, H_hat)`` numpy arrays.
* :func:`decompose_from_schema` consumes a dict of cached arrays plus
  an :data:`OutputSchema` string, which identifies the cache format
  (logits with a sample axis, evidential Dirichlet alphas, DDU
  probabilities and density). The schema is declared in each method's
  config (``method_config['output_schema']``), so the cache and
  decomposition layer is method-agnostic: a new method needs a
  wrapper, a schema entry in its config, and a per-schema
  decomposition function.

The losses are the log loss (``cross_entropy``), the 0/1 loss
(``zero_one``), and the squared and absolute losses. Both wrappers
connect probly's torch-based primitives to the numpy-only caching layer
of the experiment pipeline.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from probly.quantification._validation import (
    _check_1d_finite_real,
    _check_3d_finite_real,
    _check_loss_string,
    _check_support_matches_k,
)

from .classification import cross_entropy_decomposition, zero_one_decomposition
from .ddu import ddu_decomposition
from .decomposition import (
    AdditiveDecomposition,
    AleatoricEpistemicDecomposition,
    AleatoricEpistemicTotalDecomposition,
    CachingDecomposition,
    Decomposition,
)
from .entropy import CredalSetEntropyDecomposition, SecondOrderEntropyDecomposition
from .evidential import evidential_decomposition
from .regression import absolute_decomposition, squared_decomposition
from .zero_one import SecondOrderZeroOneDecomposition

#: Implementation version, recorded with cached decompositions; caches
#: computed with a different version are recomputed.
_DECOMPOSITION_VERSION = 2

LossName = Literal["cross_entropy", "zero_one", "squared", "absolute"]

#: Output-cache schema identifier. Each UQ-method wrapper declares one
#: of these in its method config (``method_config['output_schema']``);
#: ``decompose_from_schema`` dispatches on the string. A new schema
#: must be added both here and in the body of :func:`decompose_from_schema`.
OutputSchema = Literal[
    "logits_nks",  # (N, K, S) raw class scores; sampling-based methods.
    "evidential_alpha",  # (N, K) Dirichlet alphas + (N,) evidence scalar.
    "ddu_probs_density",  # (N, K) softmax probs + (N,) marginal log-density.
]


def decompose(
    logits: np.ndarray,
    loss: LossName,
    support: np.ndarray,
) -> dict[str, np.ndarray]:
    """Dispatch to the per-loss decomposition function.

    Args:
        logits: ``(N, K, S)`` ``float32`` raw class scores. Coerced via
            ``np.asarray(..., dtype=np.float32)``. Must be 3-D, finite,
            and real.
        loss: One of ``"cross_entropy"``, ``"zero_one"``, ``"squared"``,
            ``"absolute"``.
        support: ``(K,)`` array of class labels. Required dtype and
            interpretation:

                cross_entropy: any (ignored).
                zero_one:      any (ignored).
                squared:       integer or float-valued; treated as
                               real-valued labels.
                absolute:      same.

    Returns:
        Dict with keys ``A_hat``, ``E_hat``, ``H_hat``. Per-loss shape
        contract::

            Loss          | H_hat shape | dtype
            cross_entropy | (N, K)      | float32 -- soft predictor
            zero_one      | (N,)        | int64   -- argmax label
            squared       | (N,)        | float32 -- mean predictor
            absolute      | (N,)        | float32 -- median predictor

        ``A_hat`` and ``E_hat`` are always ``(N,)`` ``float32``
        regardless of loss.

    Raises:
        TypeError: If ``loss`` is not a string or ``support``/``logits``
            have a non-numeric dtype.
        ValueError: If ``loss`` is unknown, ``logits`` is not 3-D,
            ``support`` length mismatches the ``K`` axis, or any input
            contains non-finite entries.
    """
    loss_validated = _check_loss_string(loss)
    logits_arr = np.asarray(logits, dtype=np.float32)
    logits_arr = _check_3d_finite_real(logits_arr, name="logits")
    support_arr = _check_1d_finite_real(support, name="support")
    _check_support_matches_k(support_arr, int(logits_arr.shape[1]))

    if loss_validated == "cross_entropy":
        return cross_entropy_decomposition(logits_arr, support_arr)
    if loss_validated == "zero_one":
        return zero_one_decomposition(logits_arr, support_arr)
    if loss_validated == "squared":
        return squared_decomposition(logits_arr, support_arr)
    return absolute_decomposition(logits_arr, support_arr)


def decompose_from_schema(
    predictions: dict[str, Any],
    loss: LossName,
    support: np.ndarray,
    *,
    schema: OutputSchema,
) -> dict[str, np.ndarray]:
    """Schema-aware dispatcher to the per-schema decomposition function.

    The cache schema is the output format a method writes to
    ``predictions.npz`` (``logits`` of shape ``(N, K, S)`` for
    sampling-based methods, ``alpha`` and ``evidence`` for evidential
    methods, ``probs`` and ``density`` for DDU). The schema is
    declared in each method's config; this dispatcher reads the
    corresponding keys from ``predictions`` and routes to the
    matching decomposition function.

    Args:
        predictions: Dict of cached numpy arrays keyed by their name
            in ``predictions.npz``. The required keys depend on
            ``schema``:

                ``"logits_nks"``       -> ``predictions["logits"]`` of shape ``(N, K, S)``.
                ``"evidential_alpha"`` -> ``predictions["alpha"]`` of shape ``(N, K)`` and
                                          ``predictions["evidence"]`` of shape ``(N,)``.
                ``"ddu_probs_density"`` -> ``predictions["probs"]`` of shape ``(N, K)`` and
                                          ``predictions["density"]`` of shape ``(N,)``.

        loss: One of ``"cross_entropy"``, ``"zero_one"``,
            ``"squared"``, ``"absolute"``. All three schemas support
            all four losses.
        support: ``(K,)`` array of class labels. Same contract as
            :func:`decompose`. The evidential and DDU paths ignore it
            for ``cross_entropy`` and ``zero_one`` and require it for
            ``squared`` and ``absolute``.
        schema: Cache schema identifier. See :data:`OutputSchema`.

    Returns:
        Dict with keys ``A_hat``, ``E_hat``, ``H_hat``. Per-loss
        ``H_hat`` shape contract is documented in :func:`decompose`
        and is preserved by every schema-specific decomposition.

    Raises:
        TypeError: If ``loss`` or ``schema`` is not a string.
        ValueError: If ``schema`` or ``loss`` is unknown, the
            schema-required keys are missing from ``predictions``, a
            per-schema constraint is violated (e.g. evidential alphas
            must be positive, DDU probs must be row-stochastic), or
            ``support`` is missing for a squared or absolute loss on
            the evidential or DDU path.
    """
    if not isinstance(schema, str):
        msg = f"`schema` must be a string, got {type(schema).__name__}."
        raise TypeError(msg)
    if schema == "logits_nks":
        if "logits" not in predictions:
            msg = (
                f"schema={schema!r} requires `predictions['logits']` of shape "
                f"(N, K, S); got keys {sorted(predictions)}."
            )
            raise ValueError(msg)
        return decompose(predictions["logits"], loss, support)
    if schema == "evidential_alpha":
        missing = {"alpha", "evidence"} - set(predictions)
        if missing:
            msg = (
                f"schema={schema!r} requires keys {{'alpha', 'evidence'}} in "
                f"`predictions`; missing {sorted(missing)} (got {sorted(predictions)})."
            )
            raise ValueError(msg)
        # The evidential decomposition supports all four losses.
        # cross_entropy and zero_one ignore ``support``; squared and
        # absolute require it, because it gives the scalar value of
        # each Dirichlet column.
        return evidential_decomposition(
            predictions["alpha"],
            predictions["evidence"],
            loss,  # ty: ignore[invalid-argument-type]
            support=support,
        )
    if schema == "ddu_probs_density":
        missing = {"probs", "density"} - set(predictions)
        if missing:
            msg = (
                f"schema={schema!r} requires keys {{'probs', 'density'}} in "
                f"`predictions`; missing {sorted(missing)} (got {sorted(predictions)})."
            )
            raise ValueError(msg)
        # DDU supports all four losses, with the same ``support``
        # requirement as the evidential decomposition.
        return ddu_decomposition(
            predictions["probs"],
            predictions["density"],
            loss,  # ty: ignore[invalid-argument-type]
            support=support,
        )
    msg = f"unknown output_schema: {schema!r}; expected one of {OutputSchema.__args__!r}."  # type: ignore[attr-defined]
    raise ValueError(msg)


__all__ = [
    "_DECOMPOSITION_VERSION",
    "AdditiveDecomposition",
    "AleatoricEpistemicDecomposition",
    "AleatoricEpistemicTotalDecomposition",
    "CachingDecomposition",
    "CredalSetEntropyDecomposition",
    "Decomposition",
    "LossName",
    "OutputSchema",
    "SecondOrderEntropyDecomposition",
    "SecondOrderZeroOneDecomposition",
    "absolute_decomposition",
    "cross_entropy_decomposition",
    "ddu_decomposition",
    "decompose",
    "decompose_from_schema",
    "evidential_decomposition",
    "squared_decomposition",
    "zero_one_decomposition",
]
