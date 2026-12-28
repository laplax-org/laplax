"""Posterior covariance functions for various curvature estimates."""

from dataclasses import dataclass
from functools import partial

import jax

from laplax.curv.diagonal import (
    create_diagonal_curvature,
    diagonal_curvature_to_precision,
    diagonal_posterior_state_to_cov,
    diagonal_posterior_state_to_scale,
    diagonal_prec_to_posterior_state,
)
from laplax.curv.full import (
    create_full_curvature,
    full_curvature_to_precision,
    full_posterior_state_to_cov,
    full_posterior_state_to_scale,
    full_prec_to_posterior_state,
)
from laplax.curv.kfac.posterior import (
    kfac_curvature_to_precision,
    kfac_posterior_state_to_cov,
    kfac_posterior_state_to_scale,
    kfac_prec_to_posterior_state,
)
from laplax.curv.low_rank import (
    create_low_rank_curvature,
    low_rank_curvature_to_precision,
    low_rank_posterior_state_to_cov,
    low_rank_posterior_state_to_scale,
    low_rank_prec_to_posterior_state,
)
from laplax.enums import CurvApprox, LowRankMethod
from laplax.types import (
    Callable,
    CurvatureKeyType,
    CurvatureMV,
    FlatParams,
    Float,
    Kwargs,
    Layout,
    PosteriorState,
    PriorArguments,
    PyTree,
)
from laplax.util.flatten import (
    create_pytree_flattener,
    wrap_factory,
)

# -----------------------------------------------------------------------------
# General api for curvature types
# -----------------------------------------------------------------------------

CURVATURE_METHODS: dict[CurvatureKeyType, Callable] = {
    CurvApprox.FULL: create_full_curvature,
    CurvApprox.DIAGONAL: create_diagonal_curvature,
    CurvApprox.LANCZOS: create_low_rank_curvature,
    CurvApprox.LOBPCG: partial(
        create_low_rank_curvature, low_rank_method=LowRankMethod.LOBPCG
    ),
}

CURVATURE_PRECISION_METHODS: dict[CurvatureKeyType, Callable] = {
    CurvApprox.FULL: full_curvature_to_precision,
    CurvApprox.DIAGONAL: diagonal_curvature_to_precision,
    CurvApprox.LANCZOS: low_rank_curvature_to_precision,
    CurvApprox.LOBPCG: low_rank_curvature_to_precision,
}

CURVATURE_TO_POSTERIOR_STATE: dict[CurvatureKeyType, Callable] = {
    CurvApprox.FULL: full_prec_to_posterior_state,
    CurvApprox.DIAGONAL: diagonal_prec_to_posterior_state,
    CurvApprox.LANCZOS: low_rank_prec_to_posterior_state,
    CurvApprox.LOBPCG: low_rank_prec_to_posterior_state,
}

CURVATURE_STATE_TO_SCALE: dict[CurvatureKeyType, Callable] = {
    CurvApprox.FULL: full_posterior_state_to_scale,
    CurvApprox.DIAGONAL: diagonal_posterior_state_to_scale,
    CurvApprox.LANCZOS: low_rank_posterior_state_to_scale,
    CurvApprox.LOBPCG: low_rank_posterior_state_to_scale,
}

CURVATURE_STATE_TO_COV: dict[CurvatureKeyType, Callable] = {
    CurvApprox.FULL: full_posterior_state_to_cov,
    CurvApprox.DIAGONAL: diagonal_posterior_state_to_cov,
    CurvApprox.LANCZOS: low_rank_posterior_state_to_cov,
    CurvApprox.LOBPCG: low_rank_posterior_state_to_cov,
}


# -----------------------------------------------------------------------------
# General api for creating posterior functions
# -----------------------------------------------------------------------------


# KFAC is constructed from a model, so it is absent from CURVATURE_METHODS.
# Its completed representation uses the common posterior pipeline.
CURVATURE_PRECISION_METHODS[CurvApprox.KFAC] = kfac_curvature_to_precision
CURVATURE_TO_POSTERIOR_STATE[CurvApprox.KFAC] = kfac_prec_to_posterior_state
CURVATURE_STATE_TO_COV[CurvApprox.KFAC] = kfac_posterior_state_to_cov
CURVATURE_STATE_TO_SCALE[CurvApprox.KFAC] = kfac_posterior_state_to_scale


@dataclass
class Posterior:
    state: PosteriorState
    cov_mv: Callable[[PosteriorState], Callable[[FlatParams], FlatParams]]
    scale_mv: Callable[[PosteriorState], Callable[[FlatParams], FlatParams]]


def estimate_curvature_from_mv(
    curv_type: CurvApprox | str,
    mv: CurvatureMV,
    layout: Layout | None = None,
    **kwargs: Kwargs,
) -> PyTree:
    """Estimate a curvature representation from a supplied MVP.

    Args:
        curv_type: Full, diagonal, low-rank, or registered custom approximation.
        mv: Curvature-vector product in the layout's parameter ordering.
        layout: Parameter PyTree or flat parameter count. None leaves the
            vector layout unchanged.
        **kwargs: Options passed to the selected curvature estimator.

    Returns:
        A full, diagonal, low-rank, or registered custom representation.

    Raises:
        ValueError: If KFAC is requested without the model and data.
    """
    if curv_type == CurvApprox.KFAC:
        msg = (
            "KFAC requires model_fn, params, and data. "
            "Use laplax.api.estimate_curvature_from_model or laplax.api.laplace."
        )
        raise ValueError(msg)

    curv_estimate = CURVATURE_METHODS[curv_type](mv, layout=layout, **kwargs)
    return jax.tree.map(
        lambda x: x.block_until_ready() if isinstance(x, jax.Array) else x,
        curv_estimate,
    )


# Preserve existing imports and MVP-based calls.
estimate_curvature = estimate_curvature_from_mv


def set_posterior_fn(
    curv_type: CurvatureKeyType,
    curv_estimate: PyTree,
    *,
    layout: Layout,
    **kwargs: Kwargs,
) -> Callable:
    """Set the posterior function based on the curvature estimate.

    Args:
        curv_type: Curvature approximation enum, corresponding string, or
            registered custom name. KFAC expects a prepared KFACCurvature.
        curv_estimate: Estimated curvature.
        layout: Defines the input/output layout of the corresponding curvature-vector
            products. If `None` or an integer, no flattening/unflattening is used.
        **kwargs: Additional key-word arguments (unused).

    Returns:
        A function that computes the posterior state.

    Raises:
        ValueError: When layout is neither an integer, a PyTree, nor None.
    """
    del kwargs
    if layout is not None and not isinstance(layout, int | PyTree):
        msg = "Layout must be an integer, PyTree or None."
        raise ValueError(msg)

    # Create functions for flattening and unflattening if required
    if layout is None or isinstance(layout, int):
        flatten = unflatten = None
    else:
        # Use custom flatten/unflatten functions for complex pytrees
        flatten, unflatten = create_pytree_flattener(layout)

    def posterior_fn(
        prior_arguments: PriorArguments,
        loss_scaling_factor: Float = 1.0,
    ) -> PosteriorState:
        """Compute the posterior state.

        Args:
            prior_arguments: Prior arguments for the posterior.
            loss_scaling_factor: Factor by which the user-provided loss function is
                scaled. Defaults to 1.0.

        Returns:
            PosteriorState: Dictionary containing:

                - 'state': Updated state of the posterior.
                - 'cov_mv': Function to compute covariance matrix-vector product.
                - 'scale_mv': Function to compute scale matrix-vector product.
        """
        # Calculate posterior precision.
        precision = CURVATURE_PRECISION_METHODS[curv_type](
            curv_estimate=curv_estimate,
            prior_arguments=prior_arguments,
            loss_scaling_factor=loss_scaling_factor,
        )

        # Calculate posterior state
        state = CURVATURE_TO_POSTERIOR_STATE[curv_type](precision)

        # Extract matrix-vector product
        scale_mv_from_state = CURVATURE_STATE_TO_SCALE[curv_type]
        cov_mv_from_state = CURVATURE_STATE_TO_COV[curv_type]

        return Posterior(
            state=state,
            cov_mv=wrap_factory(cov_mv_from_state, flatten, unflatten),
            scale_mv=wrap_factory(scale_mv_from_state, flatten, unflatten),
        )

    return posterior_fn


def create_posterior_fn(
    curv_type: CurvApprox | str,
    mv: CurvatureMV,
    layout: Layout | None = None,
    **kwargs: Kwargs,
) -> Callable:
    """Factory function to create the posterior function given a curvature type.

    This convenience function estimates curvature from an MVP. For KFAC,
    use laplax.api.laplace or pass prepared curvature to set_posterior_fn.

    This sets up the posterior function, which can then be initiated using
    `prior_arguments` by computing a specified curvature approximation and encoding the
    sequential computational order of:

        1. `CURVATURE_PRECISION_METHODS`
        2. `CURVATURE_TO_POSTERIOR_STATE`
        3. `CURVATURE_STATE_TO_SCALE`
        4. `CURVATURE_STATE_TO_COV`

    All methods are selected from the corresponding dictionary by the `curv_type`
    argument. New methods can be registered using the
    :func:`laplax.register.register_curvature_method` method.
    See the :mod:`laplax.register` module for more details.

    Args:
        curv_type: Type of curvature approximation (`CurvApprox.FULL`,
            `CurvApprox.DIAGONAL`, `CurvApprox.LANCZOS`, `CurvApprox.LOBPCG`) or
            corresponding string (`'full'`, `'diagonal'`, `'lanczos'`, `'lobpcg'`).
        mv: Function representing the curvature.
        layout: Defines the format of the layout for matrix-vector products. If `None`
            or an integer, no flattening/unflattening is used.
        **kwargs: Additional keyword arguments passed to the curvature estimation
            function.

    Returns:
        A posterior function that takes the `prior_arguments` and returns the
            `posterior_state`.
    """
    # Retrieve the curvature estimator based on the provided type
    curv_estimate = estimate_curvature_from_mv(
        curv_type, mv=mv, layout=layout, **kwargs
    )

    # Set posterior fn based on curv_estimate
    posterior_fn = set_posterior_fn(curv_type, curv_estimate, layout=layout)

    return posterior_fn
