"""Compatibility checks for the vendored tagging primitives and graph matcher."""

# These tests intentionally exercise the internal vendored backend directly.
# ruff: noqa: PLC2701, SLF001

from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from laplax.curv.kfac._vendor import layers_and_loss_tags as tags
from laplax.curv.kfac._vendor import tag_graph_matcher as matcher


def assert_trees_close(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=1e-5, atol=1e-6)


def tag_and_check_model(model, params, inputs, *, params_index=0):
    """Check numerical behavior before examining whether dense recognition works.

    Returns:
        The tagged callable after checking its outputs and parameter Jacobian.
    """
    args = (params, inputs) if params_index == 0 else (inputs, params)
    tagged = matcher.auto_register_tags(
        model, args, params_index=params_index, compute_only_loss_tags=False
    )
    assert_trees_close(jax.jit(tagged)(*args), model(*args))
    assert_trees_close(
        jax.jacrev(tagged, argnums=params_index)(*args),
        jax.jacrev(model, argnums=params_index)(*args),
    )
    tangents = jax.tree.map(jnp.ones_like, args)
    assert_trees_close(
        jax.jvp(tagged, args, tangents),
        jax.jvp(model, args, tangents),
    )
    return tagged


def collect_layer_values(closed, flat_args):
    """Evaluate tagged intermediates, descending into ordinary JIT calls.

    Returns:
        Graph outputs and the layer metadata/values in execution order.
    """
    graph = closed.jaxpr
    env = dict(zip(graph.invars, flat_args, strict=True))
    env.update(zip(graph.constvars, closed.consts, strict=True))
    records = []
    for eqn in graph.eqns:
        values = matcher.read_env(env, eqn.invars)
        if eqn.primitive.name in {"pjit", "jit"}:
            result, nested = collect_layer_values(eqn.params["jaxpr"], values)
            records.extend(nested)
        else:
            result = matcher.eval_jaxpr_eqn(eqn, values)
        if isinstance(eqn.primitive, tags.LayerTag):
            records.append((eqn.params, eqn.primitive.layer_data(values, eqn.params)))
        env.update(zip(eqn.outvars, result, strict=True))
    return matcher.read_env(env, graph.outvars), records


def assert_dense_layer_data(
    tagged,
    params,
    inputs,
    layers,
    *,
    transposed_weights=False,
    input_batch_axis=0,
    activation_fn=jax.nn.tanh,
    params_index=0,
):
    """Verify original parameter identities and intermediates using axis metadata."""
    args = (params, inputs) if params_index == 0 else (inputs, params)
    closed = jax.make_jaxpr(tagged)(*args)
    _, records = collect_layer_values(closed, jax.tree.leaves(args))
    variants = [metadata["meta"].variant for metadata, _ in records]
    assert variants == ["dense"] * len(layers), f"Unexpected tags: {variants}"

    # Parameter identity matters: Haiku orders bias before weight in its dict,
    # and repeated hidden widths prevent us from identifying layers by shape.
    leaf_indices = {
        id(leaf): index for index, leaf in enumerate(jax.tree.leaves(params))
    }
    assert len(leaf_indices) == len(jax.tree.leaves(params))
    graph_params = tagged._func_graph.params_vars
    registered_params = {
        tuple(graph_params.index(var) for var in location.top_level_parameters)
        for location in tagged._tag_locations
    }
    expected_params = set()
    for weight, bias in layers:
        layer_params = (weight,) if bias is None else (weight, bias)
        expected_params.add(tuple(leaf_indices[id(param)] for param in layer_params))
    assert registered_params == expected_params

    activation = jnp.moveaxis(inputs, input_batch_axis, 0)
    orientations = (
        (transposed_weights,) * len(layers)
        if isinstance(transposed_weights, bool)
        else transposed_weights
    )
    for (metadata, data), (weight, bias), transpose in zip(
        records, layers, orientations, strict=True
    ):
        assert len(data.inputs) == len(data.outputs) == 1
        assert metadata["weight_input_axis"] == (1 if transpose else 0)
        assert metadata["weight_output_axis"] == (0 if transpose else 1)
        assert_trees_close(data.params[0], weight)
        z = activation @ (weight.T if transpose else weight)
        if bias is not None:
            assert_trees_close(data.params[1], bias)
            z = z + jnp.ravel(bias)
        assert_trees_close(
            jnp.moveaxis(data.inputs[0], metadata["input_batch_axis"], 0), activation
        )
        assert_trees_close(
            jnp.moveaxis(data.outputs[0], metadata["output_batch_axis"], 0), z
        )
        activation = activation_fn(z)


@pytest.mark.parametrize("with_bias", [False, True])
def test_dense_tag_preserves_forward_and_derivatives(with_bias):
    """Exercise the primitive's batching, lowering, and differentiation rules."""
    inputs = jnp.arange(15, dtype=jnp.float32).reshape(5, 3) / 10
    params = {"W": jnp.arange(6, dtype=jnp.float32).reshape(3, 2) / 10}
    if with_bias:
        params["b"] = jnp.array([0.2, -0.1])

    def reference(p, x):
        z = x @ p["W"]
        if with_bias:
            z = z + p["b"]
        return jnp.tanh(z)

    def tagged(p, x):
        z = x @ p["W"]
        if with_bias:
            z = z + p["b"]
        z = tags.register_dense(z, x, p["W"], p.get("b"))
        return jnp.tanh(z)

    reference_batch = jax.vmap(reference, in_axes=(None, 0))
    tagged_batch = jax.vmap(tagged, in_axes=(None, 0))
    assert_trees_close(
        jax.jit(tagged_batch)(params, inputs), reference_batch(params, inputs)
    )

    # Checking both arguments detects unintended derivative paths through the
    # tag's extra input/parameter operands, rather than only its output operand.
    assert_trees_close(
        jax.jit(jax.jacrev(tagged_batch, argnums=(0, 1)))(params, inputs),
        jax.jacrev(reference_batch, argnums=(0, 1))(params, inputs),
    )
    tangents = jax.tree.map(jnp.ones_like, (params, inputs))
    assert_trees_close(
        jax.jvp(tagged_batch, (params, inputs), tangents),
        jax.jvp(reference_batch, (params, inputs), tangents),
    )


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_auto_tagging_finds_affine_layers_and_parameter_leaves(with_bias, nested):
    """Match a three-layer MLP without framework objects or registered losses."""
    widths = (4, 5, 3, 2)
    inputs = jnp.arange(24, dtype=jnp.float32).reshape(6, 4) / 20
    layers = tuple(
        {"W": jnp.arange(d_in * d_out, dtype=jnp.float32).reshape(d_in, d_out) / 30}
        for d_in, d_out in pairwise(widths)
    )
    if with_bias:
        for layer, width in zip(layers, widths[1:], strict=True):
            layer["b"] = jnp.linspace(-0.1, 0.1, width)
    params = {"network": {"layers": layers}} if nested else layers

    def model(p, x):
        model_layers = p["network"]["layers"] if nested else p
        for index, layer in enumerate(model_layers):
            x = x @ layer["W"]
            if with_bias:
                x = x + layer["b"]
            if index < len(model_layers) - 1:
                x = jnp.tanh(x)
        return x

    tagged = matcher.auto_register_tags(
        model, (params, inputs), params_index=0, compute_only_loss_tags=False
    )
    assert_trees_close(jax.jit(tagged)(params, inputs), model(params, inputs))
    assert_trees_close(
        jax.jacrev(tagged)(params, inputs), jax.jacrev(model)(params, inputs)
    )

    closed = jax.make_jaxpr(tagged)(params, inputs)
    layer_eqns = [
        eqn for eqn in closed.jaxpr.eqns if isinstance(eqn.primitive, tags.LayerTag)
    ]
    assert len(layer_eqns) == len(layers)
    leaves_per_layer = 2 if with_bias else 1
    observed_vars = []
    for index, eqn in enumerate(layer_eqns):
        assert eqn.params["meta"].variant == "dense"
        data = tags.layer_eqn_data(eqn)
        start = index * leaves_per_layer
        assert data.params == tuple(
            closed.jaxpr.invars[start : start + leaves_per_layer]
        )
        assert data.inputs[0].aval.shape == (inputs.shape[0], widths[index])
        assert data.outputs[0].aval.shape == (inputs.shape[0], widths[index + 1])
        observed_vars.extend((*data.inputs, *data.outputs))

    # Read the tagged intermediates to check that outputs are affine
    # pre-activations, and inputs are the activations entering the next layer.
    capture_graph = closed.jaxpr.replace(outvars=observed_vars)
    observed = jax.core.eval_jaxpr(
        capture_graph, closed.consts, *jax.tree.leaves((params, inputs))
    )
    activation = inputs
    for index, layer in enumerate(layers):
        z = activation @ layer["W"]
        if with_bias:
            z = z + layer["b"]
        assert_trees_close(observed[2 * index], activation)
        assert_trees_close(observed[2 * index + 1], z)
        activation = jnp.tanh(z)


@pytest.mark.parametrize(
    ("affine", "transposed_weights"),
    [
        pytest.param(lambda x, w, b: x @ w + b, False, id="operator"),
        pytest.param(lambda x, w, b: jnp.matmul(x, w) + b, False, id="matmul"),
        pytest.param(lambda x, w, b: jnp.dot(x, w) + b, False, id="dot"),
        pytest.param(
            lambda x, w, b: jnp.tensordot(x, w, axes=([-1], [0])) + b,
            False,
            id="tensordot",
        ),
        pytest.param(
            lambda x, w, b: jnp.einsum("ni,io->no", x, w) + b, False, id="einsum"
        ),
        pytest.param(
            lambda x, w, b: jnp.einsum("...i,io->...o", x, w) + b,
            False,
            id="einsum-ellipsis",
        ),
        pytest.param(
            lambda x, w, b: jnp.einsum("ni,oi->no", x, w) + b,
            True,
            id="einsum-output-input",
        ),
        pytest.param(
            lambda x, w, b: jnp.einsum("oi,ni->no", w, x) + b,
            True,
            id="einsum-weight-first",
        ),
        pytest.param(
            lambda x, w, b: jnp.tensordot(x, w, axes=((1,), (1,))) + b,
            True,
            id="tensordot-output-input",
        ),
        pytest.param(lambda x, w, b: b + x @ w, False, id="bias-first"),
        pytest.param(lambda x, w, b: x @ w + b[None, :], False, id="bias-newaxis"),
        pytest.param(
            lambda x, w, b: x @ w + b.reshape(1, -1), False, id="bias-reshape"
        ),
        pytest.param(
            lambda x, w, b: x @ w + jnp.broadcast_to(b, (x.shape[0], b.shape[0])),
            False,
            id="bias-broadcast",
        ),
        pytest.param(
            lambda x, w, b: jax.lax.dot_general(x, w, (((1,), (0,)), ((), ()))) + b,
            False,
            id="lax-dot-general",
        ),
        pytest.param(
            lambda x, w, b: jax.vmap(lambda row: row @ w + b)(x), False, id="vmap"
        ),
        pytest.param(
            lambda x, w, b: x @ w.T + b,
            True,
            id="output-input-weights",
        ),
        pytest.param(
            lambda x, w, b: x @ jnp.swapaxes(w, 0, 1) + b,
            True,
            id="swapaxes-weight",
        ),
        pytest.param(
            lambda x, w, b: (w @ x.T).T + b,
            True,
            id="transpose-input-output",
        ),
        pytest.param(
            lambda x, w, b: (w.T @ x.T).T + b,
            False,
            id="transpose-all-operands",
        ),
        pytest.param(
            lambda x, w, b: jax.vmap(lambda row: w @ row + b)(x),
            True,
            id="vmap-weight-times-input",
        ),
        pytest.param(
            lambda x, w, b: jax.vmap(lambda row: w.T @ row + b)(x),
            False,
            id="vmap-transposed-weight-times-input",
        ),
        pytest.param(
            lambda x, w, b: x @ w.T.T + b,
            False,
            id="double-weight-transpose",
        ),
        pytest.param(
            lambda x, w, b: jnp.sum(x[:, :, None] * w[None, :, :], axis=1) + b,
            False,
            id="elementwise-multiply-reduce",
        ),
        pytest.param(
            lambda x, w, b: jnp.sum(x[:, None, :] * w[None, :, :], axis=-1) + b,
            True,
            id="elementwise-output-input",
        ),
        pytest.param(
            lambda x, w, b: jnp.add(jnp.matmul(x, w), b), False, id="explicit-add"
        ),
    ],
)
def test_affine_expression_recognition(affine, transposed_weights):
    """Equivalent numerical expressions need not produce matching Jaxpr graphs."""
    inputs = jnp.arange(15, dtype=jnp.float32).reshape(5, 3) / 10
    weight = jnp.arange(6, dtype=jnp.float32).reshape(3, 2) / 10
    bias = jnp.array([0.2, -0.1])
    params = {"w": weight.T if transposed_weights else weight, "b": bias}

    def model(p, x):
        return affine(x, p["w"], p["b"])

    # Verify that every test expression is actually the same affine function.
    assert_trees_close(model(params, inputs), inputs @ weight + bias)
    tagged = tag_and_check_model(model, params, inputs)
    assert_dense_layer_data(
        tagged,
        params,
        inputs,
        [(params["w"], params["b"])],
        transposed_weights=transposed_weights,
    )


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("activation_fn", [jax.nn.tanh, jax.nn.relu])
@pytest.mark.parametrize("jit_model", [False, True])
def test_haiku_mlp_dense_tags(with_bias, activation_fn, jit_model):
    """Use Haiku's real init/apply API and parameter tree without weight sharing."""
    hk = pytest.importorskip("haiku")
    inputs = jax.random.normal(jax.random.key(1), (6, 4))

    def forward(x):
        return hk.nets.MLP(
            [5, 5, 2], with_bias=with_bias, activation=activation_fn, name="mlp"
        )(x)

    network = hk.without_apply_rng(hk.transform(forward))
    params = network.init(jax.random.key(2), inputs)
    layers = [
        (params[f"mlp/~/linear_{i}"]["w"], params[f"mlp/~/linear_{i}"].get("b"))
        for i in range(3)
    ]
    model = jax.jit(network.apply) if jit_model else network.apply
    tagged = tag_and_check_model(model, params, inputs)
    assert_dense_layer_data(tagged, params, inputs, layers, activation_fn=activation_fn)


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("activation_fn", [jax.nn.tanh, jax.nn.relu])
@pytest.mark.parametrize(
    ("batch_size", "in_size", "out_size", "depth"),
    [(6, 4, 2, 2), (1, 1, 1, 0), (1, 4, 1, 2)],
)
def test_equinox_mlp_dense_tags(
    with_bias, activation_fn, batch_size, in_size, out_size, depth
):
    """Partition actual Equinox modules into array parameters and static state."""
    eqx = pytest.importorskip("equinox")
    inputs = jax.random.normal(jax.random.key(1), (batch_size, in_size))
    network = eqx.nn.MLP(
        in_size=in_size,
        out_size=out_size,
        width_size=5,
        depth=depth,
        activation=activation_fn,
        use_bias=with_bias,
        use_final_bias=with_bias,
        key=jax.random.key(2),
    )
    params, static = eqx.partition(network, eqx.is_inexact_array)

    def model(p, x):
        return jax.vmap(eqx.combine(p, static))(x)

    layers = [(layer.weight, layer.bias) for layer in params.layers]
    tagged = tag_and_check_model(model, params, inputs)
    assert_dense_layer_data(
        tagged,
        params,
        inputs,
        layers,
        transposed_weights=True,
        activation_fn=activation_fn,
    )


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("activation_fn", [jax.nn.tanh, jax.nn.relu])
@pytest.mark.parametrize("frozen_params", [False, True])
def test_flax_linen_mlp_dense_tags(with_bias, activation_fn, frozen_params):
    """Exercise Linen's init/apply API with dict and FrozenDict parameter trees."""
    nn = pytest.importorskip("flax.linen")
    core = pytest.importorskip("flax.core")

    class MLP(nn.Module):
        @nn.compact
        def __call__(self, x):
            for index, width in enumerate((5, 5, 2)):
                x = nn.Dense(width, use_bias=with_bias, name=f"layer_{index}")(x)
                if index < 2:
                    x = activation_fn(x)
            return x

    network = MLP()
    inputs = jax.random.normal(jax.random.key(1), (6, 4))
    params = network.init(jax.random.key(2), inputs)["params"]
    if frozen_params:
        params = core.freeze(params)

    def model(p, x):
        return network.apply({"params": p}, x)

    layers = [
        (params[f"layer_{i}"]["kernel"], params[f"layer_{i}"].get("bias"))
        for i in range(3)
    ]
    tagged = tag_and_check_model(model, params, inputs)
    assert_dense_layer_data(tagged, params, inputs, layers, activation_fn=activation_fn)


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("activation_fn", [jax.nn.tanh, jax.nn.relu])
def test_flax_nnx_mlp_dense_tags(with_bias, activation_fn):
    """Exercise NNX's graph/state split while retaining its parameter PyTree."""
    nnx = pytest.importorskip("flax.nnx")

    class MLP(nnx.Module):
        def __init__(self):
            rngs = nnx.Rngs(2)
            layers = [
                nnx.Linear(d_in, d_out, use_bias=with_bias, rngs=rngs)
                for d_in, d_out in pairwise((4, 5, 5, 2))
            ]
            # Flax 0.12 requires marking the list as data. Flax 0.10 lacks nnx.data.
            self.layers = nnx.data(layers) if hasattr(nnx, "data") else layers

        def __call__(self, x):
            for index, layer in enumerate(self.layers):
                x = layer(x)
                if index < 2:
                    x = activation_fn(x)
            return x

    graph, params = nnx.split(MLP())
    inputs = jax.random.normal(jax.random.key(1), (6, 4))

    def model(p, x):
        return nnx.merge(graph, p)(x)

    layers = [
        (
            params["layers"][i]["kernel"].value,
            params["layers"][i]["bias"].value if with_bias else None,
        )
        for i in range(3)
    ]
    tagged = tag_and_check_model(model, params, inputs)
    assert_dense_layer_data(tagged, params, inputs, layers, activation_fn=activation_fn)


@pytest.mark.parametrize("params_index", [0, 1])
@pytest.mark.parametrize("wrapper", ["plain", "jit-model", "jit-layers"])
@pytest.mark.parametrize(
    "biases", [(False, False, False), (True, True, True), (True, False, True)]
)
def test_mixed_mlp_layouts(params_index, wrapper, biases):
    """Mix weight orientations, biases, argument orders, and JIT boundaries."""
    inputs = jax.random.normal(jax.random.key(0), (3, 4))
    orientations = (False, True, False)
    weights = []
    offsets = []
    for index, (d_in, d_out) in enumerate(pairwise((4, 5, 5, 2))):
        weight = jax.random.normal(jax.random.key(index + 1), (d_in, d_out)) / 3
        weights.append(weight.T if orientations[index] else weight)
        offsets.append(jnp.linspace(-0.2, 0.2, d_out) if biases[index] else None)
    params = {"matrices": weights, "offsets": offsets}

    def row_layer(x, weight, bias):
        z = x @ weight
        return z + bias if bias is not None else z

    def column_layer(x, weight, bias):
        return jax.vmap(
            lambda row: weight @ row + bias if bias is not None else weight @ row
        )(x)

    if wrapper == "jit-layers":
        row_layer, column_layer = jax.jit(row_layer), jax.jit(column_layer)

    def forward(p, x):
        for index in range(3):
            layer_fn = column_layer if orientations[index] else row_layer
            x = layer_fn(x, p["matrices"][index], p["offsets"][index])
            if index < 2:
                x = jax.nn.relu(x)
        return x

    def input_first(x, p):
        return forward(p, x)

    model = forward if params_index == 0 else input_first
    if wrapper == "jit-model":
        model = jax.jit(model)
    tagged = tag_and_check_model(model, params, inputs, params_index=params_index)
    assert_dense_layer_data(
        tagged,
        params,
        inputs,
        list(zip(weights, offsets, strict=True)),
        transposed_weights=orientations,
        activation_fn=jax.nn.relu,
        params_index=params_index,
    )


@pytest.mark.parametrize("biases", [(False,) * 3, (True,) * 3, (True, False, True)])
@pytest.mark.parametrize("jit_model", [False, True])
def test_whole_model_vmap_with_mixed_weight_orientations(biases, jit_model):
    """Keep axis metadata when vmap propagates column batches between layers."""
    widths = (2, 4, 3, 2)
    inputs = jax.random.normal(jax.random.key(0), (7, widths[0]))
    orientations = (False, True, False)
    params = []
    for index, (d_in, d_out) in enumerate(pairwise(widths)):
        weight = jax.random.normal(jax.random.key(index + 1), (d_in, d_out)) / 3
        layer = {"w": weight.T if orientations[index] else weight}
        if biases[index]:
            layer["b"] = jnp.linspace(-0.2, 0.1, d_out)
        params.append(layer)
    params = tuple(params)

    def single_model(p, x):
        for index, layer in enumerate(p):
            x = layer["w"] @ x if orientations[index] else x @ layer["w"]
            if biases[index]:
                x = x + layer["b"]
            if index < len(p) - 1:
                x = jnp.tanh(x)
        return x

    model = jax.vmap(single_model, in_axes=(None, 0))
    if jit_model:
        model = jax.jit(model)
    tagged = tag_and_check_model(model, params, inputs)
    assert_dense_layer_data(
        tagged,
        params,
        inputs,
        [(layer["w"], layer.get("b")) for layer in params],
        transposed_weights=orientations,
    )


@pytest.mark.parametrize("transposed_weights", [False, True])
@pytest.mark.parametrize("bias_style", ["none", "vector", "matrix"])
def test_column_batch_layout(transposed_weights, bias_style):
    """Feature-first input/output arrays need their actual batch axes recorded."""
    inputs = jax.random.normal(jax.random.key(0), (4, 3))
    weight = jax.random.normal(jax.random.key(1), (4, 2))
    params = {"weight": weight.T if transposed_weights else weight}
    if bias_style != "none":
        bias = jnp.array([-0.2, 0.1])
        params["bias"] = bias[:, None] if bias_style == "matrix" else bias

    def model(p, x):
        w = p["weight"] if transposed_weights else p["weight"].T
        z = w @ x
        if bias_style == "vector":
            z = z + p["bias"][:, None]
        elif bias_style == "matrix":
            z = z + p["bias"]
        return z

    tagged = tag_and_check_model(model, params, inputs)
    assert_dense_layer_data(
        tagged,
        params,
        inputs,
        [(params["weight"], params.get("bias"))],
        transposed_weights=transposed_weights,
        input_batch_axis=1,
    )


@pytest.mark.parametrize("transposed_weights", [False, True])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("bias_first", [False, True])
def test_row_bias_parameter_shape(transposed_weights, with_bias, bias_first):
    """A separate bias leaf may already have its broadcast shape (1, outputs)."""
    inputs = jax.random.normal(jax.random.key(0), (3, 4))
    weight = jax.random.normal(jax.random.key(1), (4, 2))
    params = {"w": weight.T if transposed_weights else weight}
    if with_bias:
        params["b"] = jnp.array([[-0.2, 0.1]])

    def model(p, x):
        z = x @ (p["w"].T if transposed_weights else p["w"])
        if with_bias:
            z = p["b"] + z if bias_first else z + p["b"]
        return z

    tagged = tag_and_check_model(model, params, inputs)
    assert_dense_layer_data(
        tagged,
        params,
        inputs,
        [(params["w"], params.get("b"))],
        transposed_weights=transposed_weights,
    )


@pytest.mark.parametrize(
    "model",
    [
        lambda p, x: x * p["w"] + p["b"],
        lambda p, x: x @ jnp.sin(p["w"]) + p["b"],
        lambda p, x: x @ p["w"] @ p["w"] + p["b"],
    ],
    ids=["hadamard", "nonlinear-weight-parameterization", "shared-weight"],
)
def test_non_dense_or_shared_weights_are_not_registered_as_dense(model):
    """New patterns must not misclassify superficially similar unsupported graphs."""
    params = {"w": jnp.arange(9, dtype=jnp.float32).reshape(3, 3), "b": jnp.ones(3)}
    inputs = jnp.ones((3, 3))
    tagged = tag_and_check_model(model, params, inputs)
    _, records = collect_layer_values(
        jax.make_jaxpr(tagged)(params, inputs), jax.tree.leaves((params, inputs))
    )
    assert all(meta["meta"].variant != "dense" for meta, _ in records)
