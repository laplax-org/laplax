"""Kronecker factors for summed, unhalved squared-error GGN curvature."""

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from laplax.curv.kfac.tracing import LayerSpec, LayerVJP


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("input_factor", "output_factor"),
    meta_fields=("spec",),
)
@dataclass(frozen=True)
class LayerFactors:
    """Store one layer's metadata and its two curvature factors.

    Attributes:
        spec: Parameter-leaf indices and original axis conventions.
        input_factor: A = batch mean of augmented activation outer products.
        output_factor: B = twice the batch sum of pre-activation Jacobian
            Gram matrices, matching Laplax's MSE output Hessian of 2I.
    """

    spec: LayerSpec
    input_factor: jax.Array
    output_factor: jax.Array


@partial(
    jax.tree_util.register_dataclass,
    data_fields=("blocks",),
    meta_fields=(),
)
@dataclass(frozen=True)
class KFACFactors:
    """Store the raw data-curvature factors for all layers.

    Attributes:
        blocks: Layer factors in the same order as the tracer.
    """

    blocks: tuple[LayerFactors, ...]


def create_kfac_factors(layer_vjp: LayerVJP) -> KFACFactors:
    r"""Compute KFAC factors for summed, unhalved squared-error loss.

    The represented loss is sum((predictions - targets)**2), with raw
    GGN curvature 2 * sum_n(J_n.T @ J_n). This matches Laplax's MSE
    convention with no additional dataset multiplier.

    For each layer, the factors are

        A = (1 / N) * sum_n(a_bar_n @ a_bar_n.T)
        B = 2 * sum_n(S_n.T @ S_n),

    where a_bar is the layer input, augmented with a 1 if a bias exists,
    and S_n is the output Jacobian with respect to that pre-activation.
    Thus B sums over both examples and output coordinates.

    For column-vectorized weights of shape (output, augmented_input),
    kron(A, B) is the layer's raw KFAC block. Posterior data/prior scaling
    is handled in the posterior pipeline.

    Predictions must have shape (N, C), with N > 0 and C > 0. The
    tracer's layer arrays must have batch axis zero, and examples must
    be processed independently.

    Args:
        layer_vjp: Predictions, layer metadata, activations, and pullback.

    Returns:
        The layer factors representing the raw MSE data curvature.
    """
    batch_size, output_size = layer_vjp.outputs.shape

    input_factors = []
    output_factors = []

    # Compute A once per layer and allocate an initially zero B.
    for spec, activation, preactivation in zip(
        layer_vjp.layers,
        layer_vjp.activations,
        layer_vjp.preactivations,
        strict=True,
    ):
        # Our tags list the weight first, followed by the optional bias.
        if len(spec.parameter_indices) == 2:
            ones = jnp.ones((batch_size, 1), dtype=activation.dtype)
            activation = jnp.concatenate((activation, ones), axis=1)

        input_factors.append((activation.T @ activation) / batch_size)

        width = preactivation.shape[1]
        output_factors.append(jnp.zeros((width, width), dtype=preactivation.dtype))

    # Each seed selects one output coordinate for every example.
    for coordinate in range(output_size):
        seed = jnp.zeros_like(layer_vjp.outputs)
        seed = seed.at[:, coordinate].set(1.0)

        # One pullback gives derivatives for every layer and example.
        gradients = layer_vjp.pullback(seed)

        # Sum over examples and output coordinates; MSE contributes the 2.
        output_factors = [
            factor + 2 * (gradient.T @ gradient)
            for factor, gradient in zip(output_factors, gradients, strict=True)
        ]

    blocks = tuple(
        LayerFactors(
            spec=spec,
            input_factor=input_factor,
            output_factor=output_factor,
        )
        for spec, input_factor, output_factor in zip(
            layer_vjp.layers, input_factors, output_factors, strict=True
        )
    )

    return KFACFactors(blocks=blocks)
