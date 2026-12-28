from collections.abc import Callable  # Type annotation for callable objects.
from dataclasses import dataclass  # Generate simple data containers.

import jax
import jax.numpy as jnp
from jax.extend import core  # Provides the Jaxpr variable type.

from laplax.curv.kfac._vendor import layers_and_loss_tags as tags
from laplax.curv.kfac._vendor import tag_graph_matcher as matcher
from laplax.types import ModelFn, Params

_DENSE_AXES = {
    "input_batch_axis",
    "output_batch_axis",
    "weight_input_axis",
    "weight_output_axis",
}


def _validate_dense_tag(
    eqn: core.JaxprEqn, parameter_ids: dict[core.Var, int], params: Params
) -> None:
    """Check that the tag describes a dense layer with known axes.

    Raises:
        ValueError: If the tag is unsupported or lacks axis metadata.
    """
    variant = eqn.params["meta"].variant
    if variant == "dense" and _DENSE_AXES.issubset(eqn.params):
        return

    leaves = jax.tree_util.tree_leaves_with_path(params)
    paths = [
        jax.tree_util.keystr(leaves[parameter_ids[var]][0]) or "<root>"
        for var in tags.layer_eqn_data(eqn).params
        if isinstance(var, core.Var) and var in parameter_ids
    ]
    names = ", ".join(paths) or "<unknown>"
    if variant == "dense":
        msg = f"KFAC dense tag for {names} is missing required axis metadata."
    else:
        msg = (
            f"KFAC supports only dense layers. Could not match {names} "
            f"to a supported dense layer (tag: {variant})."
        )
    raise ValueError(msg)


@dataclass(frozen=True)
class LayerSpec:
    """Static metadata describing one tagged dense layer."""

    # Positions in jax.tree.leaves(params), ordered as weight, then optional bias.
    parameter_indices: tuple[int, ...]

    # Batch axes in the original arrays referenced by the tag.
    input_batch_axis: int
    output_batch_axis: int

    # Input/output feature axes in the original weight parameter.
    weight_input_axis: int
    weight_output_axis: int


@dataclass(frozen=True)
class LayerVJP:
    """Values and a pullback evaluated at fixed parameters and inputs."""

    # Model predictions, with batched scalar outputs expanded to (N, 1).
    outputs: jax.Array

    # Layer metadata, in graph traversal order.
    layers: tuple[LayerSpec, ...]

    # Inputs to each affine layer, normalized to batch axis zero.
    activations: tuple[jax.Array, ...]

    # Outputs of each affine layer, normalized to batch axis zero.
    preactivations: tuple[jax.Array, ...]

    # Maps an output cotangent to one pre-activation cotangent per layer.
    pullback: Callable[[jax.Array], tuple[jax.Array, ...]]


def create_layer_vjp(
    model_fn: ModelFn,
    params: Params,
    inputs: jax.Array,
    *,
    vmap_over_data: bool = True,
) -> LayerVJP:
    """Expose layer values and model-output VJPs with respect to pre-activations.

    If vmap_over_data=True, provide a single-example model returning
    (C,) or a scalar (). Supply the full input batch with batch axis 0.
    This function uses vmap to evaluate the model over that batch.

    If vmap_over_data=False, provide an already-batched model returning
    (N, C) or scalar predictions (N,), with output batch axis 0.

    Unsupported tags and dense tags missing axis metadata raise ValueError
    with the affected parameter paths when available.
    The tracer does not visit tags inside `jax.lax.scan` bodies, so layers
    inside a scan are unsupported even with separate parameter leaves.

    Returns:
        Layer values and a pullback at fixed parameters and inputs. Layer
        arrays and pullback results are normalized to batch axis zero.

    """

    def batched_model(p, x):
        # Adapt Laplax's single-example model convention to a whole batch.
        if vmap_over_data:
            return jax.vmap(lambda xi: model_fn(input=xi, params=p))(x)

        # An already-batched model can be called directly.
        return model_fn(input=x, params=p)

    # Discover dense layers and insert their tags.
    tagged = matcher.auto_register_tags(
        batched_model,
        (params, inputs),
        params_index=0,
        compute_only_loss_tags=False,
    )

    closed = jax.make_jaxpr(tagged)(params, inputs)

    flat_args = jax.tree.leaves((params, inputs))

    num_params = len(jax.tree.leaves(params))

    parameter_ids = {
        var: index for index, var in enumerate(closed.jaxpr.invars[:num_params])
    }

    layers = []
    activations = []
    native_preactivations = []

    def evaluate(graph, arguments, parameter_ids, perturbations):
        # Map graph variables to their current numerical values
        env = {}

        matcher.write_env(env, graph.jaxpr.constvars, graph.consts)
        matcher.write_env(env, graph.jaxpr.invars, arguments)

        for eqn in graph.jaxpr.eqns:
            values = matcher.read_env(env, eqn.invars)

            if eqn.primitive.name in {"jit", "pjit"}:
                nested = eqn.params["jaxpr"]

                nested_ids = {
                    inner: parameter_ids[outer]
                    for inner, outer in zip(
                        nested.jaxpr.invars, eqn.invars, strict=True
                    )
                    if isinstance(outer, core.Var) and outer in parameter_ids
                }

                result = evaluate(nested, values, nested_ids, perturbations)
            elif isinstance(eqn.primitive, tags.LayerTag):
                if perturbations is None:
                    _validate_dense_tag(eqn, parameter_ids, params)
                data = eqn.primitive.layer_data(values, eqn.params)

                (z,) = data.outputs

                if perturbations is None:
                    symbols = tags.layer_eqn_data(eqn)

                    spec = LayerSpec(
                        parameter_indices=tuple(
                            parameter_ids[var] for var in symbols.params
                        ),
                        input_batch_axis=eqn.params["input_batch_axis"],
                        output_batch_axis=eqn.params["output_batch_axis"],
                        weight_input_axis=eqn.params["weight_input_axis"],
                        weight_output_axis=eqn.params["weight_output_axis"],
                    )

                    layers.append(spec)

                    activations.append(
                        jnp.moveaxis(data.inputs[0], spec.input_batch_axis, 0)
                    )

                    native_preactivations.append(z)

                    result = [z]

                else:
                    result = [z + next(perturbations)]

            else:
                result = matcher.eval_jaxpr_eqn(eqn, values)

            matcher.write_env(env, eqn.outvars, result)
        return matcher.read_env(env, graph.jaxpr.outvars)

    # First forward pass: collect layer metadata, activations, and native z values.
    evaluate(closed, flat_args, parameter_ids, None)

    # Freeze the recorded layer ordering into a tuple.
    layers = tuple(layers)

    # One zero perturbation array per layer, preserving its native shape.
    zeros = tuple(jnp.zeros_like(z) for z in native_preactivations)

    def perturbed_forward(epsilons):
        # Start a fresh iterator on every evaluation.
        # Our model returns one array, so the graph has one output leaf.
        (output,) = evaluate(closed, flat_args, parameter_ids, iter(epsilons))
        # Normalize scalar predictions inside the VJP so seeds also use (N, 1).
        if output.ndim == 1:
            output = output[:, None]
        return output

    # Evaluate at epsilon = 0 and construct the reusable reverse-mode pullback.
    outputs, epsilon_pullback = jax.vjp(perturbed_forward, zeros)

    def pullback(output_cotangent):
        (native_gradients,) = epsilon_pullback(output_cotangent)

        # Present every layer's pre-activation cotangent with batch axis first.
        return tuple(
            jnp.moveaxis(gradient, spec.output_batch_axis, 0)
            for spec, gradient in zip(layers, native_gradients, strict=True)
        )

    # Also present the saved pre-activation values with batch axis first.
    preactivations = tuple(
        jnp.moveaxis(z, spec.output_batch_axis, 0)
        for spec, z in zip(layers, native_preactivations, strict=True)
    )

    # Return the numerical values, metadata, and reusable pullback together.
    return LayerVJP(
        outputs=outputs,
        layers=layers,
        activations=tuple(activations),
        preactivations=preactivations,
        pullback=pullback,
    )
