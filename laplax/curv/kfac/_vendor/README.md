# Vendored KFAC-JAX tagging

Source: [google-deepmind/kfac-jax](https://github.com/google-deepmind/kfac-jax).
Revision: [`6567eb076e7e39af443d2d8dfafd3425119d8417`](https://github.com/google-deepmind/kfac-jax/tree/6567eb076e7e39af443d2d8dfafd3425119d8417)
(2026-10-07).

The upstream Apache-2.0 license is included in `LICENSE`; source copyright
headers are retained. This directory is an internal dependency of Laplax's
KFAC implementation, not a public API.

## Included files and modifications

- `layers_and_loss_tags.py`: copied from KFAC-JAX's
  `kfac_jax/_src/layers_and_loss_tags.py` without changes. It defines the tags
  used to mark layers and losses, along with their JAX transformation rules.
- `tag_graph_matcher.py`: copied from KFAC-JAX's
  `kfac_jax/_src/tag_graph_matcher.py` and modified for Laplax. It recognizes
  layer computations in a traced model and inserts tags. Our changes reduce
  external dependencies and extend dense-layer recognition, as described below.
- `utils.py`: created by copying only the type aliases and `filter_sequence`
  helper needed by the matcher from KFAC-JAX's `kfac_jax/_src/utils/types.py`
  and `kfac_jax/_src/utils/misc.py`. This avoids importing the rest of KFAC-JAX's
  utilities and their dependencies.

To reduce external dependencies, we replaced `absl.logging` with Python's
standard `logging` module and both uses of `immutabledict` with read-only
dictionary views provided by `types.MappingProxyType`. These mappings are
used for lookups; the matcher does not rely on hashing the mappings themselves.

To recognize more ways of writing dense layers, we added
`MLP_DENSE_GRAPH_PATTERNS`: 88 patterns covering different affine expressions,
weight orientations, and bias shapes for two-dimensional layer arrays. They
also record the batch and weight axes needed by Laplax's tracer. This includes
intermediate arrays shaped `(features, batch)`, which can arise when `vmap`
transforms models mixing `W @ a` and `a @ W`. Our patterns are tried before the
original patterns.

The matcher recognizes both `pjit` and `jit` so it can find dense layers
inside JIT-compiled functions before and after the JAX 0.7 primitive rename.

Runtime dependencies are JAX, NumPy, and the Python standard library. No new
project dependencies are added: NumPy is already required by the JAX stack.
Neither `absl-py`, `immutabledict`, nor the full `kfac-jax` package is required
by this vendored subset.

The upstream tracer, loss-function implementations, curvature estimators,
and optimizer are not included. The presence of other upstream layer patterns (conv2d, scale and shift) does not imply that Laplax currently supports their curvature blocks.

## Usage boundary

`auto_register_tags` defaults to retaining only computation associated with
registered losses. For a forward-only model returning a single output array,
use `compute_only_loss_tags=False` to preserve the forward output. The
`params_index` argument identifies the positional parameter-PyTree argument.

The tagger recognizes dense layers whose weight leaves have shape
`(d_in, d_out)` or `(d_out, d_in)`. The added patterns recognize different ways of
expressing the layer's matrix multiplication and optional bias addition:
for example, `X @ W + b`, `X @ W.T + b`, and `W @ x + b` inside `vmap`.
They also recognize forms that express matrix multiplication as elementwise
multiplication followed by summation over input features. Biases may be absent
or stored in a separate parameter leaf as a vector `(d_out,)` or a matrix
shaped for broadcasting: `(1, d_out)` for batch-first outputs, or `(d_out, 1)`
for feature-first outputs.

Each new dense tag records the following extra metadata in its Jaxpr equation:

`input_batch_axis`: Batch axis in the tagged activation array: 0 or 1
`output_batch_axis`: Batch axis in the tagged pre-activation array: 0 or 1
`weight_input_axis`: Input-feature axis of the original weight leaf
`weight_output_axis`: Output-feature axis of the original weight leaf

The tags reference the original parameter leaves, including weights that the
forward computation transposes. Weight orientation is not inferred from shape
alone, so square matrices are handled as well. Numerical layer inputs/outputs
can be normalized with `moveaxis(array, batch_axis, 0)`. Bias leaves retain
their original shapes and can be flattened when constructing a block.

For example, a vmapped Equinox layer without bias can have a `(features, batch)`
pre-activation even when its input was `(batch, features)`. The input and output
batch axes must be read independently. The preserved inner dot's
`dimension_numbers` describes that dot's operands; use the explicit fields
above to interpret the tag's operands and original weight leaf.

Laplax's current KFAC implementation supports only MLP dense layers whose
layer inputs and outputs are two-dimensional arrays. The dense-layer patterns
we added record the axis fields listed above for these arrays. The matcher also
retains the original KFAC-JAX patterns, including patterns for other layer types;
their presence does not extend the layer types supported by Laplax's KFAC
implementation.

## Compatibility checks

The matcher uses [`jax.extend`](https://docs.jax.dev/en/latest/jax.extend.html)
to inspect JAXPR equations and identify layers by primitive names. These JAX
internals can change between releases. The table records individual runs of
`tests/test_curv/test_kfac_vendor.py` on Python 3.13. Only the first row uses
the JAX version in the project's `uv.lock`.

| JAX and jaxlib | Haiku | Equinox | Flax | Vendor tests |
| --- | --- | --- | --- | --- |
| 0.6.1 | 0.0.14 | 0.12.2 | 0.10.6 | 104 passed |
| 0.8.2 | 0.0.17 | 0.13.8 | 0.12.2 | 104 passed |
| 0.8.3 | 0.0.17 | 0.13.8 | 0.12.2 | 104 passed |
| 0.12.2 | 0.0.17 | 0.13.8 | 0.12.12 | 100 passed, 4 failed at NNX import |

With JAX 0.12.2 and Flax 0.12.12, `import flax.nnx` fails even outside Laplax.
Flax tries to import `_registry` from `jax._src.tree_util` before the four NNX
tests can construct a model or call the tagger.

- Dense tags preserve forward values, JIT, vmap, and forward/reverse derivatives.
- Automatic tagging discovers three affine layers, their original weight/bias
  leaves, and the numerical layer inputs and pre-activations.
- Detection covers tuple and nested-dictionary PyTrees, with and without biases.

The additional cases check actual framework models without weight sharing and
equivalent affine expressions:

| Case | Dense recognition |
| --- | --- |
| Haiku `hk.nets.MLP`, with/without biases, tanh/ReLU, plain/JIT-wrapped | Passes |
| Equinox `eqx.nn.MLP`, partitioned into parameters/static state and vmapped, with/without biases, tanh/ReLU, different depths and singleton dimensions | Passes |
| Flax Linen `nn.Dense` MLP, dict/FrozenDict parameters, with/without biases, tanh/ReLU | Passes |
| Flax NNX `nnx.Linear` MLP, graph/state split, with/without biases, tanh/ReLU | Passes where NNX imports successfully |
| `X @ W + b`, `jnp.matmul`, `jnp.dot`, `jnp.tensordot`, `jnp.einsum`, `jax.lax.dot_general` | Passes |
| Bias added first, reshaped, expanded with a new axis, or explicitly broadcast | Passes |
| `vmap(lambda x: x @ W + b)` | Passes |
| `X @ W.T + b`, vmapped `W @ x`, vmapped `W.T @ x`, swapaxes, and transposed input/output expressions | Passes |
| `X @ W.T.T + b` | Passes |
| Elementwise multiplication followed by reduction, both weight orientations | Passes |
| Feature-first input/output batches; vector or matrix-shaped bias leaves | Passes |
| Mixed weight orientations and bias presence in one MLP; grouped parameter lists; parameters in argument position 0 or 1 | Passes |
| JIT around the full model or individual affine layers | Passes |
| Hadamard operations, nonlinear weight parameterizations, and reused weights | Correctly not tagged as dense |

Forward values, parameter Jacobians, JVPs, and JIT execution are checked before
dense recognition in the extended cases. Successful detection also checks
original parameter identities, weight-axis metadata, and numerical layer
inputs/pre-activations normalized using the recorded batch axes. Generic and
scale-and-shift tags do not count as dense-layer matches. The checks descend
into JIT calls to inspect nested tags.

Framework tests use `pytest.importorskip` when a framework is unavailable.
These frameworks remain optional for Laplax users.

This covers the tested ordinary rank-two MLP forms, not arbitrary algebraically
equivalent programs. Parameter packing/reparameterization, arbitrary casts,
augmented-input/concatenated-parameter formulations, custom differentiation
primitives, dynamic control flow, extra batch axes, and other JAX/framework
versions are not established as supported by these tests. Weight sharing remains
outside the intended MLP scope. Extending a pattern must preserve both the
original parameter mapping and the meaning of its recorded axes.

## Source checksums

SHA-256 of the original upstream files, before local modifications:

| Upstream path | SHA-256 |
| --- | --- |
| `kfac_jax/_src/layers_and_loss_tags.py` | `a75053cc4abd70ca45ab17eab660129e886d3dfcd9c7fae4e8a7fb9acca0a45b` |
| `kfac_jax/_src/tag_graph_matcher.py` | `38e1a7427f2c40daf7b68c0dc338a1cf04a74ca5df0911d0622b8bf925cb8516` |
| `kfac_jax/_src/utils/types.py` | `6c3358923e6c32fc13cf3b93c483b8cbcda00b994f60c2dc3a3558cba5e0a871` |
| `kfac_jax/_src/utils/misc.py` | `472df52d4e3004b9e7bb1f0bf9f760fa422e40f3009a5955b49ceafbe1aabb52` |
| `LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
