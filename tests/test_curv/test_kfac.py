"""KFAC for summed squared error on dense MLPs without weight sharing.

Section 5.2 of "Kronecker-factored Approximate Curvature (KFAC) From Scratch"
(arXiv:2507.05127v1, pp. 47-50) gives two exact cases for the GGN. Equality
holds for each layer's diagonal block. KFAC omits cross-layer blocks.
"""

from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from laplax import api
from laplax.curv import cov
from laplax.curv.ggn import create_ggn_mv
from laplax.curv.kfac._vendor import layers_and_loss_tags as tags  # noqa: PLC2701
from laplax.curv.kfac.factors import KFACFactors, create_kfac_factors
from laplax.curv.kfac.posterior import (
    kfac_curvature_to_precision,
    kfac_precision_logdet,
    prepare_kfac_curvature,
)
from laplax.curv.kfac.tracing import create_layer_vjp
from laplax.enums import CalibrationObjective, CurvApprox, LossFn
from laplax.eval.likelihood import marginal_log_likelihood
from laplax.eval.pushforward import (
    lin_pred_cov,
    lin_pred_mean,
    lin_setup,
    set_lin_pushforward,
)
from laplax.util.flatten import create_pytree_flattener


@pytest.fixture(autouse=True)
def double_precision():
    """Use tight dense-reference tolerances without changing other test modules."""
    enable_x64 = (
        jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    )
    with enable_x64():
        yield


def fail_if_called(*args, **kwargs):
    del args, kwargs
    pytest.fail("This operation must not be called on this path.")


def dense_operator(operator, params):
    """Evaluate a PyTree operator on the native flat basis.

    Returns:
        Its dense matrix, with one result per column.
    """
    flatten, unflatten = create_pytree_flattener(params)
    basis = jnp.eye(flatten(params).size)
    return jax.vmap(lambda v: flatten(operator(unflatten(v))))(basis).T


def make_mlp(biases, *, activation=None, batch_size=5, output_size=2):
    """Build three layers, storing the middle weight in (out, in) order.

    Returns:
        The single-example model, its parameter PyTree and a batch of data.
    """
    rng = np.random.default_rng(3)
    layers = []
    for i, (d_in, d_out) in enumerate(pairwise((3, 4, 3, output_size))):
        weight = jnp.asarray(rng.normal(size=(d_in, d_out)) / 2)
        layer = {"w": weight.T if i == 1 else weight}
        if biases[i]:
            layer["b"] = jnp.linspace(-0.2, 0.1, d_out)
        layers.append(layer)

    def model(*, input, params):
        for i, layer in enumerate(params):
            input = layer["w"] @ input if i == 1 else input @ layer["w"]
            if "b" in layer:
                input = input + layer["b"]
            if activation is not None and i < len(params) - 1:
                input = activation(input)
        return input

    data = {
        "input": jnp.asarray(rng.normal(size=(batch_size, 3))),
        "target": jnp.asarray(rng.normal(size=(batch_size, output_size))),
    }
    return model, tuple(layers), data


def layer_indices(params):
    """Locate [W | b] in the flat PyTree using the known MLP layout.

    Yields:
        A matrix of parameter indices for each layer, independent of the tags.
    """
    flatten, unflatten = create_pytree_flattener(params)
    indices = unflatten(jnp.arange(flatten(params).size))
    for i, layer in enumerate(indices):
        weight = layer["w"] if i == 1 else layer["w"].T
        if "b" in layer:
            weight = np.column_stack((weight, layer["b"]))
        yield np.asarray(weight)


def assert_blocks_match_ggn(model, params, data):
    """Compare every augmented layer block with an independently computed GGN."""
    trace = create_layer_vjp(model, params, data["input"])
    blocks = create_kfac_factors(trace).blocks
    ggn = dense_operator(create_ggn_mv(model, params, data, loss_fn=LossFn.MSE), params)

    for i, (block, indices) in enumerate(
        zip(blocks, layer_indices(params), strict=True)
    ):
        # Column flattening gives A ⊗ B. Row flattening reverses the factors.
        a, b = block.input_factor, block.output_factor
        for order, actual in (("F", np.kron(a, b)), ("C", np.kron(b, a))):
            flat = indices.ravel(order=order)
            expected = ggn[np.ix_(flat, flat)]
            assert np.any(expected)  # Guard against an entirely inactive ReLU network.
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-9,
                atol=1e-10,
                err_msg=f"layer {i}, order {order}",
            )


@pytest.mark.parametrize("activation", [jnp.tanh, jax.nn.sigmoid, jax.nn.relu])
@pytest.mark.parametrize("copies", [1, 4])
def test_single_example_mlp_matches_ggn(activation, copies):
    """Paper Test 1. Identical examples have identical layer inputs."""
    model, params, data = make_mlp(
        (True, False, True), activation=activation, batch_size=1
    )

    def nonlinear_model(*, input, params):
        # Apply the nonlinearity to the output layer too, as in Snippet 25.
        return activation(model(input=input, params=params))

    repeated = jax.tree.map(lambda x: jnp.repeat(x, copies, axis=0), data)
    assert_blocks_match_ggn(nonlinear_model, params, repeated)


@pytest.mark.parametrize("biases", [(False,) * 3, (True,) * 3, (True, False, True)])
@pytest.mark.parametrize("output_size", [1, 2])
def test_deep_linear_regression_matches_ggn(biases, output_size):
    """Paper Test 2. Pre-activation Jacobians are constant across distinct inputs."""
    model, params, data = make_mlp(biases, batch_size=6, output_size=output_size)
    assert_blocks_match_ggn(jax.jit(model), params, data)


# For distinct examples in a nonlinear MLP, check A and B separately.


def tanh_reference_factors(params, inputs):
    """Differentiate the part of the network after each affine layer directly.

    Yields:
        The mean input outer product and summed MSE Jacobian Gram matrix.
    """
    weights = (params[0]["w"], params[1]["w"].T, params[2]["w"])
    a = inputs
    for i, layer in enumerate(params):
        augmented = np.column_stack((a, np.ones(len(a)))) if "b" in layer else a
        z = a @ weights[i] + layer.get("b", 0)

        def tail(preactivation, start=i + 1):
            for j in range(start, len(params)):
                bias = params[j].get("b", 0)
                preactivation = jnp.tanh(preactivation) @ weights[j] + bias
            return preactivation

        # S has axes (example, model output, layer output).
        s = jax.vmap(jax.jacrev(tail))(z)
        yield augmented.T @ augmented / len(a), 2 * np.einsum("nci,ncj->ij", s, s)
        a = jnp.tanh(z)


@pytest.mark.parametrize("biases", [(False,) * 3, (True, False, True)])
def test_nonlinear_factors_match_explicit_jacobians(biases):
    model, params, data = make_mlp(biases, activation=jnp.tanh)
    trace = create_layer_vjp(model, params, data["input"])
    blocks = create_kfac_factors(trace).blocks
    reference = tanh_reference_factors(params, data["input"])
    for block, (a, b) in zip(blocks, reference, strict=True):
        np.testing.assert_allclose(block.input_factor, a, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(block.output_factor, b, rtol=1e-9, atol=1e-10)


def test_duplicating_batch_doubles_curvature():
    """The represented raw curvature scales linearly with dataset repetitions."""
    model, params, data = make_mlp((True, False, True), activation=jnp.tanh)
    inputs = data["input"]
    original = create_kfac_factors(create_layer_vjp(model, params, inputs))
    duplicated = create_kfac_factors(
        create_layer_vjp(model, params, jnp.concatenate((inputs, inputs), axis=0))
    )
    for block, repeated in zip(original.blocks, duplicated.blocks, strict=True):
        np.testing.assert_allclose(
            repeated.input_factor, block.input_factor, rtol=1e-9, atol=1e-10
        )
        np.testing.assert_allclose(
            repeated.output_factor, 2 * block.output_factor, rtol=1e-9, atol=1e-10
        )


def test_factor_state_is_jittable_pytree():
    """Keep factors as array leaves and layer specifications as static metadata."""
    model, params, data = make_mlp((True, False, True), activation=jnp.tanh)
    inputs = data["input"]
    trace = create_layer_vjp(model, params, inputs)
    expected = create_kfac_factors(trace)
    actual = jax.jit(lambda: create_kfac_factors(trace))()
    leaves, structure = jax.tree.flatten(actual)
    restored = jax.tree.unflatten(structure, leaves)

    assert len(leaves) == 2 * len(trace.layers)
    assert tuple(block.spec for block in restored.blocks) == trace.layers
    for value, reference in zip(leaves, jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(value, reference, rtol=1e-9, atol=1e-10)


# Posterior and predictive quantities in the original parameter order.


@pytest.fixture
def problem():
    """Assemble dense KFAC for a nonlinear network without using the tracer.

    Returns:
        Model, parameters, batch and block-diagonal reference curvature.
    """
    model, params, data = make_mlp((True,) * 3, activation=jnp.tanh)
    size = sum(leaf.size for leaf in jax.tree.leaves(params))
    dense = np.zeros((size, size))
    reference = tanh_reference_factors(params, data["input"])
    for indices, (a, b) in zip(layer_indices(params), reference, strict=True):
        flat = indices.ravel(order="F")
        dense[np.ix_(flat, flat)] = np.kron(a, b)
    return model, params, data, dense


@pytest.mark.parametrize("batch_format", ["dict", "tuple", "list"])
@pytest.mark.parametrize("vmap_over_data", [True, False])
def test_kfac_bypasses_ggn_and_matches_dense_posterior(
    problem, monkeypatch, batch_format, vmap_over_data
):
    model, params, data, dense = problem
    monkeypatch.setattr(api, "GGN", fail_if_called)

    def batched_model(*, input, params):
        return jax.vmap(lambda x: model(input=x, params=params))(input)

    batch = data
    if batch_format == "tuple":
        batch = (data["input"], data["target"])
    elif batch_format == "list":
        batch = [data["input"], data["target"]]
    posterior_fn, estimate = api.laplace(
        model if vmap_over_data else batched_model,
        params,
        batch,
        loss_fn="mse",
        curv_type="kfac",
        num_curv_samples=len(data["input"]),
        num_total_samples=len(data["input"]),
        vmap_over_data=vmap_over_data,
        curv_mv_jit=True,
    )
    arguments = {"prior_prec": 0.7, "sigma_squared": 1.3}
    posterior = posterior_fn(arguments, loss_scaling_factor=2.0)
    structured = kfac_curvature_to_precision(
        estimate, arguments, loss_scaling_factor=2.0
    )
    precision = (1.3 * dense + 0.7 * np.eye(len(dense))) / 2
    covariance = dense_operator(jax.jit(posterior.cov_mv(posterior.state)), params)
    scale = dense_operator(jax.jit(posterior.scale_mv(posterior.state)), params)
    np.testing.assert_allclose(
        kfac_precision_logdet(structured), np.linalg.slogdet(precision)[1], rtol=1e-9
    )
    eigenvalues, eigenvectors = np.linalg.eigh(precision)
    expected_scale = (eigenvectors * eigenvalues ** (-0.5)) @ eigenvectors.T
    np.testing.assert_allclose(
        covariance, np.linalg.inv(precision), rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(scale, expected_scale, rtol=1e-9, atol=1e-10)


def test_changing_prior_reuses_prepared_curvature(problem, monkeypatch):
    model, params, data, dense = problem
    posterior_fn, _ = api.laplace(model, params, data, loss_fn="mse", curv_type="kfac")
    monkeypatch.setattr(api, "create_kfac", fail_if_called)
    monkeypatch.setattr(jnp.linalg, "eigh", fail_if_called)
    for prior in (0.2, 3.0):
        posterior = posterior_fn({"prior_prec": prior})
        actual = dense_operator(posterior.cov_mv(posterior.state), params)
        expected = np.linalg.inv(dense + prior * np.eye(len(dense)))
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("with_bias", [True, False])
def test_rank_deficient_single_layer_matches_exact_ggn(with_bias):
    params = {"w": jnp.arange(6.0).reshape(2, 3) / 5}
    if with_bias:
        params["b"] = jnp.zeros(3)

    def model(*, input, params):
        return input @ params["w"] + (params["b"] if with_bias else 0.0)

    data = {"input": jnp.array([[1.0, 2.0]]), "target": jnp.zeros((1, 3))}
    posterior_fn, _ = api.laplace(model, params, data, loss_fn="mse", curv_type="kfac")
    flatten, unflatten = create_pytree_flattener(params)
    jacobian = jax.jacrev(lambda p: model(input=data["input"][0], params=unflatten(p)))(
        flatten(params)
    )
    precision = 2 * jacobian.T @ jacobian + 0.8 * np.eye(flatten(params).size)
    posterior = posterior_fn({"prior_prec": 0.8})
    actual = dense_operator(posterior.cov_mv(posterior.state), params)
    np.testing.assert_allclose(actual, np.linalg.inv(precision), rtol=1e-9, atol=1e-10)


def test_marginal_likelihood_change_and_prior_gradient_match_dense(problem):
    """At fixed MAP and noise, the data-fit term cancels between two priors."""
    model, params, data, dense = problem
    estimate = api.estimate_curvature_from_model(
        model, params, data, loss_fn=LossFn.MSE, curv_type=CurvApprox.KFAC
    )

    def score(prior):
        return marginal_log_likelihood(
            estimate,
            {"prior_prec": prior},
            data,
            model,
            params,
            LossFn.MSE,
            CurvApprox.KFAC,
            vmap_over_data=True,
        )

    norm_squared = sum(np.sum(p**2) for p in jax.tree.leaves(params))
    size = len(dense)

    def prior_terms(prior):
        logdet = np.linalg.slogdet(dense + prior * np.eye(size))[1]
        return 0.5 * (size * np.log(prior) - prior * norm_squared - logdet)

    prior = 0.8
    np.testing.assert_allclose(
        score(prior) - score(1.0), prior_terms(prior) - prior_terms(1.0), rtol=1e-9
    )
    covariance = np.linalg.inv(dense + prior * np.eye(size))
    expected_grad = 0.5 * (size / prior - norm_squared - np.trace(covariance))
    np.testing.assert_allclose(
        jax.jit(jax.grad(score))(prior), expected_grad, rtol=1e-9
    )


def test_linearized_prediction_uses_kfac_covariance(problem):
    model, params, data, dense = problem
    posterior_fn, _ = api.laplace(model, params, data, loss_fn="mse", curv_type="kfac")
    pushforward = set_lin_pushforward(
        model,
        params,
        posterior_fn,
        {"prior_prec": 0.8},
        pushforward_fns=[lin_setup, lin_pred_mean, lin_pred_cov],
        num_samples=0,
    )
    flatten, unflatten = create_pytree_flattener(params)
    x = data["input"][0]
    jacobian = jax.jacrev(lambda p: model(input=x, params=unflatten(p)))(
        flatten(params)
    )
    covariance = np.linalg.inv(dense + 0.8 * np.eye(len(dense)))
    prediction = pushforward(x)
    np.testing.assert_allclose(prediction["pred_mean"], model(input=x, params=params))
    np.testing.assert_allclose(
        prediction["pred_cov"],
        jacobian @ covariance @ jacobian.T,
        rtol=1e-9,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "objective",
    [
        CalibrationObjective.NLL,
        CalibrationObjective.MARGINAL_LOG_LIKELIHOOD,
    ],
)
def test_public_calibration_accepts_kfac(problem, objective):
    model, params, data, _ = problem
    posterior_fn, estimate = api.laplace(
        model, params, data, loss_fn=LossFn.MSE, curv_type=CurvApprox.KFAC
    )
    prior, _ = api.calibration(
        posterior_fn,
        model,
        params,
        data,
        loss_fn=LossFn.MSE,
        curv_estimate=estimate,
        curv_type=CurvApprox.KFAC,
        calibration_objective=objective,
        grid_size=3,
        log_prior_prec_min=-1.0,
        log_prior_prec_max=1.0,
        num_samples=0,
    )
    assert np.isfinite(prior["prior_prec"])
    assert prior["prior_prec"] > 0


# Scalar regression and output shapes.


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("vmap_over_data", [True, False])
def test_scalar_output_matches_explicit_output_axis(batch_size, vmap_over_data):
    """Squeezing the final coordinate leaves the pullback and posterior unchanged."""
    model, params, data = make_mlp(
        (True,) * 3, activation=jnp.tanh, output_size=1, batch_size=batch_size
    )
    inputs = data["input"]
    seed = jnp.linspace(0.2, 1.3, batch_size).reshape(batch_size, 1)
    vector = jax.tree.map(jnp.ones_like, params)

    def evaluate(scalar):
        @jax.jit
        def predict(*, input, params):
            if vmap_over_data:
                y = model(input=input, params=params)
            else:
                y = jax.vmap(lambda x: model(input=x, params=params))(input)
            return y[..., 0] if scalar else y

        trace = create_layer_vjp(predict, params, inputs, vmap_over_data=vmap_over_data)
        assert trace.outputs.shape == (batch_size, 1)
        targets = data["target"][:, 0] if scalar else data["target"]
        posterior_fn, _ = api.laplace(
            predict,
            params,
            (inputs, targets),
            loss_fn="mse",
            curv_type="kfac",
            vmap_over_data=vmap_over_data,
        )
        posterior = posterior_fn({"prior_prec": 0.7})
        return (
            trace.outputs,
            trace.pullback(seed),
            create_kfac_factors(trace),
            posterior.cov_mv(posterior.state)(vector),
            posterior.scale_mv(posterior.state)(vector),
        )

    actual, expected = evaluate(True), evaluate(False)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("vmap_over_data", [True, False])
def test_higher_rank_outputs_are_not_flattened(vmap_over_data):
    params = {"w": jnp.eye(2), "b": jnp.zeros(2)}

    def model(*, input, params):
        return (input @ params["w"] + params["b"])[..., None]

    inputs = jnp.ones((3, 2))
    trace = create_layer_vjp(model, params, inputs, vmap_over_data=vmap_over_data)
    assert trace.outputs.shape == (3, 2, 1)
    with pytest.raises(ValueError, match="too many values to unpack"):
        create_kfac_factors(trace)


# Public API validation and parameter coverage.


@pytest.mark.parametrize(
    "counts",
    [
        {"num_total_samples": 5},
        {"num_curv_samples": 2, "num_total_samples": 5},
        {"num_curv_samples": 5, "num_total_samples": 2},
        {"num_curv_samples": 0, "num_total_samples": 0},
        {"num_curv_samples": -1, "num_total_samples": -1},
    ],
)
def test_kfac_rejects_invalid_sample_counts_before_tracing(problem, counts):
    _, params, data, _ = problem
    with pytest.raises(ValueError, match=r"KFAC requires .*equal and positive"):
        api.laplace(
            fail_if_called, params, data, loss_fn="mse", curv_type="kfac", **counts
        )


def test_kfac_reports_generic_parameter_path():
    params = {"w": jnp.eye(2), "extra": {"unused": jnp.ones(2)}}

    def model(*, input, params):
        return input @ params["w"]

    data = (jnp.ones((3, 2)), jnp.zeros((3, 2)))
    with pytest.raises(ValueError, match="KFAC supports only dense layers") as error:
        api.laplace(model, params, data, loss_fn="mse", curv_type="kfac")
    assert "['extra']['unused']" in str(error.value)
    assert "['w']" not in str(error.value)


def test_kfac_reports_scale_and_shift_paths_inside_jit():
    params = {"ln": {"scale": jnp.ones(2), "bias": jnp.zeros(2)}}

    @jax.jit
    def model(*, input, params):
        return input * params["ln"]["scale"] + params["ln"]["bias"]

    with pytest.raises(ValueError, match="KFAC supports only dense layers") as error:
        create_layer_vjp(model, params, jnp.ones((3, 2)))
    assert "['ln']['scale']" in str(error.value)
    assert "['ln']['bias']" in str(error.value)


def test_kfac_reports_dense_tag_without_axis_metadata():
    def model(*, input, params):
        return tags.register_dense(input @ params["w"], input, params["w"])

    with pytest.raises(ValueError, match="missing required axis metadata") as error:
        create_layer_vjp(
            model, {"w": jnp.eye(2)}, jnp.ones((3, 2)), vmap_over_data=False
        )
    assert "['w']" in str(error.value)


@pytest.mark.parametrize("stacked", [False, True])
def test_kfac_reports_missing_scanned_parameters(stacked):
    """A recognized output layer must not hide missing layers inside a scan."""
    layer = {"w": jnp.eye(2), "b": jnp.ones(2)}
    if stacked:
        layer = jax.tree.map(lambda x: jnp.stack((x, 2 * x)), layer)
    params = {"hidden": layer, "output": jnp.ones((2, 1))}

    def model(*, input, params):
        def step(x, weights):
            return x @ weights["w"] + weights["b"], None

        if stacked:
            hidden, _ = jax.lax.scan(step, input, params["hidden"])
        else:
            # One iteration uses each unstacked parameter exactly once.
            hidden, _ = jax.lax.scan(
                lambda x, _: step(x, params["hidden"]), input, None, length=1
            )
        return hidden @ params["output"]

    data = (jnp.ones((3, 2)), jnp.zeros((3, 1)))
    with pytest.raises(ValueError, match="exactly one") as error:
        api.laplace(model, params, data, loss_fn="mse", curv_type="kfac")
    assert "['hidden']['w']" in str(error.value)
    assert "['hidden']['b']" in str(error.value)
    assert "['output']" not in str(error.value)


def test_kfac_rejects_duplicate_blocks(problem):
    model, params, data, _ = problem
    trace = create_layer_vjp(model, params, data["input"])
    blocks = create_kfac_factors(trace).blocks
    duplicated = KFACFactors(blocks=(*blocks, blocks[0]))
    with pytest.raises(ValueError, match="exactly one") as error:
        prepare_kfac_curvature(duplicated, layout=params)
    assert "[0]['w']" in str(error.value)
    assert "[0]['b']" in str(error.value)
    assert "[1]" not in str(error.value)


def test_unsupported_kfac_entry_points(problem):
    model, params, data, _ = problem
    with pytest.raises(ValueError, match="supports loss_fn='mse' only"):
        api.estimate_curvature_from_model(
            model, params, data, loss_fn=LossFn.CROSS_ENTROPY, curv_type="kfac"
        )
    with pytest.raises(ValueError, match="one complete batch"):
        api.estimate_curvature_from_model(
            model, params, iter([data]), loss_fn="mse", curv_type="kfac"
        )
    with pytest.raises(TypeError, match="Unsupported KFAC options: rank"):
        api.estimate_curvature_from_model(
            model, params, data, loss_fn="mse", curv_type="kfac", rank=2
        )
    with pytest.raises(ValueError, match="requires model_fn, params, and data"):
        cov.create_posterior_fn("kfac", fail_if_called, layout=params)
