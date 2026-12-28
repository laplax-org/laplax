"""Posterior operations for dense-layer KFAC with a scalar Gaussian prior.

The curvature follows factors.py: summed, unhalved squared-error GGN.
All internal vector operations use Laplax's flat parameter ordering.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from math import prod

import jax
import jax.numpy as jnp

from laplax.curv.kfac.factors import KFACFactors
from laplax.curv.kfac.tracing import LayerSpec
from laplax.types import Float, Params, PriorArguments


@dataclass(frozen=True)
class ParameterLayout:
    """Static shapes and slice boundaries in Laplax's flattened vector."""

    shapes: tuple[tuple[int, ...], ...]
    offsets: tuple[int, ...]


@partial(
    jax.tree_util.register_dataclass,
    data_fields=(
        "input_eigenvalues",
        "input_eigenvectors",
        "output_eigenvalues",
        "output_eigenvectors",
    ),
    meta_fields=("spec",),
)
@dataclass(frozen=True)
class LayerEigensystem:
    """Eigendecompositions of A and B, plus the layer's parameter mapping."""

    spec: LayerSpec
    input_eigenvalues: jax.Array
    input_eigenvectors: jax.Array
    output_eigenvalues: jax.Array
    output_eigenvectors: jax.Array


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("blocks",),
    meta_fields=("layout",),
)
@dataclass(frozen=True)
class KFACCurvature:
    """Prepared data curvature; reusable across different prior choices."""

    blocks: tuple[LayerEigensystem, ...]
    layout: ParameterLayout


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("curvature", "data_scale", "prior_precision"),
    meta_fields=(),
)
@dataclass(frozen=True)
class KFACPrecision:
    """Represent P_l = data_scale * (A_l kron B_l) + prior_precision * I."""

    curvature: KFACCurvature
    data_scale: jax.Array
    prior_precision: jax.Array


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("curvature", "precision_eigenvalues"),
    meta_fields=(),
)
@dataclass(frozen=True)
class KFACPosteriorState:
    """Store eigenbases and a precision-eigenvalue table for every layer."""

    curvature: KFACCurvature
    precision_eigenvalues: tuple[jax.Array, ...]


def _psd_eigh(matrix: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Symmetrize a Gram factor and remove negative roundoff eigenvalues.

    Returns:
        Nonnegative eigenvalues and orthonormal eigenvectors.
    """
    eigenvalues, eigenvectors = jnp.linalg.eigh((matrix + matrix.T) / 2)
    return jnp.maximum(eigenvalues, 0), eigenvectors


def prepare_kfac_curvature(
    factors: KFACFactors,
    layout: Params,
) -> KFACCurvature:
    """Prepare factors once, before selecting or calibrating the prior.

    Each dense layer must have separate weight and optional bias leaves.
    Only parameter shapes are retained, not the MAP parameter values.

    Returns:
        Cached factor eigensystems and the parameter layout.

    Raises:
        ValueError: If a parameter leaf is missing from the blocks or repeated.
    """
    leaves = jax.tree_util.tree_leaves_with_path(layout)
    counts = Counter(
        index for block in factors.blocks for index in block.spec.parameter_indices
    )
    invalid = [
        f"{jax.tree_util.keystr(path) or '<root>'} ({counts[i]} occurrences)"
        for i, (path, _) in enumerate(leaves)
        if counts[i] != 1
    ]
    if invalid:
        msg = (
            "KFAC requires each parameter leaf to appear in exactly one block. "
            f"Invalid leaves: {', '.join(invalid)}. "
            "Dense layers inside jax.lax.scan are unsupported."
        )
        raise ValueError(msg)

    shapes = tuple(tuple(leaf.shape) for _, leaf in leaves)
    offsets = tuple(accumulate((prod(shape) for shape in shapes), initial=0))

    blocks = []
    for block in factors.blocks:
        a, qa = _psd_eigh(block.input_factor)
        b, qb = _psd_eigh(block.output_factor)
        blocks.append(
            LayerEigensystem(
                spec=block.spec,
                input_eigenvalues=a,
                input_eigenvectors=qa,
                output_eigenvalues=b,
                output_eigenvectors=qb,
            )
        )

    return KFACCurvature(
        blocks=tuple(blocks),
        layout=ParameterLayout(shapes=shapes, offsets=offsets),
    )


def kfac_curvature_to_precision(
    curv_estimate: KFACCurvature,
    prior_arguments: PriorArguments,
    loss_scaling_factor: Float = 1.0,
) -> KFACPrecision:
    """Add a scalar prior using the existing Laplax scaling convention.

    P = (sigma_squared * K + prior_prec * I) / loss_scaling_factor.

    Assumes prior_prec > 0, sigma_squared >= 0, and loss_scaling_factor > 0.
    These arguments are scalars; arbitrary diagonal priors are unsupported.

    Returns:
        A structured precision referencing the prepared curvature.
    """
    return KFACPrecision(
        curvature=curv_estimate,
        data_scale=(
            jnp.asarray(prior_arguments.get("sigma_squared", 1.0)) / loss_scaling_factor
        ),
        prior_precision=(
            jnp.asarray(prior_arguments["prior_prec"]) / loss_scaling_factor
        ),
    )


def kfac_prec_to_posterior_state(
    prec: KFACPrecision,
) -> KFACPosteriorState:
    """Shift product eigenvalues without changing the factor eigenvectors.

    Returns:
        State with one (output, augmented_input) eigenvalue table per layer.
    """
    eigenvalues = tuple(
        prec.data_scale
        * (block.output_eigenvalues[:, None] * block.input_eigenvalues[None, :])
        + prec.prior_precision
        for block in prec.curvature.blocks
    )
    return KFACPosteriorState(
        curvature=prec.curvature,
        precision_eigenvalues=eigenvalues,
    )


def _leaf_slice(layout: ParameterLayout, index: int) -> slice:
    """Locate one original parameter leaf in the global flat vector.

    Returns:
        The slice occupied by the leaf.
    """
    return slice(layout.offsets[index], layout.offsets[index + 1])


def _pack_layer(
    vector: jax.Array,
    layout: ParameterLayout,
    spec: LayerSpec,
) -> jax.Array:
    """Gather a layer into an (output, augmented_input) matrix.

    Returns:
        Canonically oriented weights, with the bias as the last column.
    """
    weight_index = spec.parameter_indices[0]
    weight = vector[_leaf_slice(layout, weight_index)].reshape(
        layout.shapes[weight_index]
    )
    weight = jnp.moveaxis(
        weight,
        (spec.weight_output_axis, spec.weight_input_axis),
        (0, 1),
    )

    if len(spec.parameter_indices) == 2:
        bias_index = spec.parameter_indices[1]
        bias = vector[_leaf_slice(layout, bias_index)].reshape(-1, 1)
        weight = jnp.concatenate((weight, bias), axis=1)

    return weight


def _unpack_layer(
    result: jax.Array,
    matrix: jax.Array,
    layout: ParameterLayout,
    spec: LayerSpec,
) -> jax.Array:
    """Restore weight orientation and write both leaves into the flat result.

    Returns:
        The flat result updated at this layer's parameter positions.
    """
    if len(spec.parameter_indices) == 2:
        weight = matrix[:, :-1]
        bias_index = spec.parameter_indices[1]
        result = result.at[_leaf_slice(layout, bias_index)].set(matrix[:, -1])
    else:
        weight = matrix

    weight = jnp.moveaxis(
        weight,
        (0, 1),
        (spec.weight_output_axis, spec.weight_input_axis),
    )
    weight_index = spec.parameter_indices[0]
    return result.at[_leaf_slice(layout, weight_index)].set(weight.reshape(-1))


def _posterior_state_to_power(
    state: KFACPosteriorState,
    exponent: float,
) -> Callable[[jax.Array], jax.Array]:
    """Build a flat-vector operator for a power of the posterior precision.

    Returns:
        A callable accepting and returning Laplax-ordered flat vectors.
    """
    # These tables are reused for every vector passed to the callable.
    multipliers = tuple(
        eigenvalues**exponent for eigenvalues in state.precision_eigenvalues
    )
    curvature = state.curvature

    def mv(vector: jax.Array) -> jax.Array:
        dtype = jnp.result_type(vector, *multipliers)
        result = jnp.zeros(vector.shape, dtype=dtype)

        for block, multiplier in zip(curvature.blocks, multipliers, strict=True):
            matrix = _pack_layer(vector, curvature.layout, block.spec)
            qa = block.input_eigenvectors
            qb = block.output_eigenvectors

            # Rotate, apply the eigenvalue power entrywise, then rotate back.
            transformed = qb.T @ matrix @ qa
            transformed = transformed * multiplier
            transformed = qb @ transformed @ qa.T

            result = _unpack_layer(result, transformed, curvature.layout, block.spec)

        return result

    return mv


def kfac_posterior_state_to_cov(
    state: KFACPosteriorState,
) -> Callable[[jax.Array], jax.Array]:
    """Return the covariance product v -> P^{-1} v."""
    return _posterior_state_to_power(state, exponent=-1.0)


def kfac_posterior_state_to_scale(
    state: KFACPosteriorState,
) -> Callable[[jax.Array], jax.Array]:
    """Return the symmetric scale product v -> P^{-1/2} v."""
    return _posterior_state_to_power(state, exponent=-0.5)


def kfac_precision_logdet(prec: KFACPrecision) -> jax.Array:
    """Compute log(det(P)) by summing log eigenvalues across all blocks.

    Returns:
        The scalar log determinant of the posterior precision.
    """
    state = kfac_prec_to_posterior_state(prec)
    return sum(
        jnp.sum(jnp.log(eigenvalues)) for eigenvalues in state.precision_eigenvalues
    )
