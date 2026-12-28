import jax
import jax.numpy as jnp
import numpy as np
import pytest
import pytest_cases

from laplax import api, curv, util
from laplax.curv import cov
from laplax.curv.cov import (
    CURVATURE_METHODS,
    CURVATURE_PRECISION_METHODS,
    CURVATURE_STATE_TO_COV,
    CURVATURE_STATE_TO_SCALE,
    CURVATURE_TO_POSTERIOR_STATE,
)
from laplax.curv.full import full_prec_to_scale
from laplax.enums import CurvApprox, LossFn

from .cases.covariance import case_posterior_covariance


@pytest.fixture(
    params=[pytest.param(seed, id=f"seed{seed}") for seed in [1, 42, 256]],
)
def key(request) -> np.random.Generator:
    return jax.random.key(request.param)


@pytest_cases.fixture
def prior_prec():
    """Fixture for precision matrix.

    Returns:
        A valid precision matrix.
    """
    return jnp.array([[3.0, 0.5], [0.5, 2.0]])


@pytest_cases.fixture
def invalid_prec():
    """Fixture for invalid precision matrix.

    Returns:
        An invalid precision matrix.
    """
    return jnp.array([[1.0, 2.0], [2.0, 1.0]])


# --------------------------------------------------------------------------------------
# Test cases
# --------------------------------------------------------------------------------------


def test_estimator_compatibility_aliases():
    assert cov.estimate_curvature is cov.estimate_curvature_from_mv
    assert curv.estimate_curvature is cov.estimate_curvature_from_mv
    assert curv.estimate_curvature_from_mv is cov.estimate_curvature_from_mv
    assert api.estimate_curvature is cov.estimate_curvature_from_mv
    assert api.estimate_curvature_from_mv is cov.estimate_curvature_from_mv


@pytest.mark.parametrize("kind", [CurvApprox.FULL, CurvApprox.DIAGONAL])
def test_laplace_preserves_mvp_scaling(kind):
    """The model-based API and the original MVP path must agree."""
    params = jnp.array([0.3, -0.5])
    data = {"input": jnp.array([[1.0, 2.0], [3.0, 1.0]]), "target": jnp.zeros((2, 1))}

    def model(*, input, params):
        return jnp.atleast_1d(input @ params)

    mv = api.GGN(model, params, data, loss_fn=LossFn.MSE, factor=2 / 5)
    expected = cov.estimate_curvature(kind, mv=mv, layout=params)
    posterior_fn, actual = api.laplace(
        model,
        params,
        data,
        loss_fn=LossFn.MSE,
        curv_type=kind,
        num_curv_samples=2,
        num_total_samples=5,
        curv_mv_jit=True,
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6)

    old_fn = cov.create_posterior_fn(kind, mv, layout=params)
    old, new = old_fn({"prior_prec": 1.0}), posterior_fn({"prior_prec": 1.0})
    for vector in jnp.eye(params.size):
        np.testing.assert_allclose(
            new.cov_mv(new.state)(vector), old.cov_mv(old.state)(vector), rtol=1e-6
        )


def test_prec_to_scale(prior_prec):
    """Test `prec_to_scale` for valid input."""
    scale = full_prec_to_scale(prior_prec)
    assert scale.shape == prior_prec.shape, (
        "Scale matrix shape should match precision matrix shape."
    )
    assert jnp.all(jnp.linalg.eigvals(scale) > 0), (
        "Scale matrix should be positive definite."
    )
    assert jnp.allclose(
        scale @ scale.T @ prior_prec, jnp.eye(prior_prec.shape[0]), atol=1e-6, rtol=1e-6
    )


# ValueError message removed from code due to jit compilation issues.
# def test_prec_to_scale_invalid(invalid_prec):
#     """Test `prec_to_scale` for invalid input."""
#     with pytest.raises(ValueError, match="matrix is not positive definite"):
#         full_prec_to_scale(invalid_prec)


@pytest_cases.parametrize_with_cases("task", cases=case_posterior_covariance)
def test_posterior_covariance_est(task):
    # Get low rank terms
    curv_estimate = CURVATURE_METHODS[task.method](
        mv=task.arr_mv,
        layout=task.layout,
        key=task.key_curv_estimate,
        rank=task.rank,
    )
    assert jnp.allclose(
        task.adjust_curv_estimate(curv_estimate),
        task.true_curv,
        atol=task.atol,
        rtol=task.rtol,
    )

    # Get and test precision matrix
    prec = CURVATURE_PRECISION_METHODS[task.method](
        curv_estimate=curv_estimate,
        prior_arguments={"prior_prec": 1.0},
    )
    prec_dense = task.adjust_prec(prec)
    assert jnp.allclose(
        prec_dense,
        task.true_curv + jnp.eye(task.size),
        atol=task.atol,
        rtol=task.rtol,
    )

    # Create posterior state
    state = CURVATURE_TO_POSTERIOR_STATE[task.method](prec)

    # Get and test scale matrix
    scale_mv = CURVATURE_STATE_TO_SCALE[task.method](state)
    scale_dense = util.mv.to_dense(scale_mv, layout=task.layout)
    assert jnp.allclose(
        scale_dense @ scale_dense.T @ prec_dense,
        jnp.eye(task.size),
        atol=task.atol,
        rtol=task.rtol,
    )

    # Get and test covariance matrix
    cov_mv = CURVATURE_STATE_TO_COV[task.method](state)
    cov_dense = util.mv.to_dense(cov_mv, layout=task.layout)
    assert jnp.allclose(
        cov_dense @ prec_dense,
        jnp.eye(task.size),
        atol=task.atol,
        rtol=task.rtol,
    )
