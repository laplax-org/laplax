"""Dense-layer KFAC curvature construction."""

from dataclasses import replace

from laplax.curv.kfac.factors import KFACFactors, create_kfac_factors
from laplax.curv.kfac.posterior import KFACCurvature, prepare_kfac_curvature
from laplax.curv.kfac.tracing import create_layer_vjp
from laplax.types import Float, InputArray, ModelFn, Params

__all__ = ["create_kfac"]


def create_kfac(
    model_fn: ModelFn,
    params: Params,
    inputs: InputArray,
    *,
    vmap_over_data: bool = True,
    factor: Float = 1.0,
) -> KFACCurvature:
    """Construct prepared KFAC for summed, unhalved squared-error GGN.

    Uses one complete batch and assumes supported dense layers.
    Layers inside `jax.lax.scan` are unsupported. Each parameter leaf must
    appear in exactly one KFAC block.
    The optional factor scales the entire data curvature, once.

    Returns:
        Factor eigensystems and parameter-layout metadata.
    """
    layer_vjp = create_layer_vjp(
        model_fn, params, inputs, vmap_over_data=vmap_over_data
    )
    factors = create_kfac_factors(layer_vjp)

    # Scaling one factor scales the Kronecker block by the same amount.
    factors = KFACFactors(
        blocks=tuple(
            replace(block, output_factor=factor * block.output_factor)
            for block in factors.blocks
        )
    )
    return prepare_kfac_curvature(factors, layout=params)
