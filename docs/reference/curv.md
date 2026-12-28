# Curvature Module

## Curvatures

Currently supported curvature-vector products are:

- **GGN-mv (Generalized Gauss-Newton):**

    $$
    v \mapsto \sum_{n=1}^{N} \mathcal{J}_\theta^\top(f_{\theta^*}(x_n)) \nabla^2_{f_{\theta^*}(x_n),f_{\theta^*}(x_n)} \ell(f_\theta(x_n), y_n) \mathcal{J}_\theta(f_{\theta^*}(x_n))\, v
    $$

- **Hessian-mv (Hessian):**
    $$
    v \mapsto \sum_{n=1}^{N} \nabla_{\theta \theta}^2 \ell(f_\theta(x_n), y_n)\,v
    $$

- **Empirical-Fisher-mv:**

    $$
    v \mapsto \sum_{n=1}^{N}\mathcal{J}_\theta^\top(f_{\theta^*}(x_n))\nabla_{f_{\theta^*}(x_n)} \ell(f_\theta(x_n), y_n)\nabla_{f_{\theta^*}(x_n)}^\top \ell(f_\theta(x_n), y_n)\mathcal{J}_\theta(f_{\theta^*}(x_n))\, v
    $$

- **MC-Fisher-mv (Monte-Carlo approximated):**

    $$
    v \mapsto \tfrac{1}{M} \sum_{n=1}^{N}\sum_{m=1}^{M}\mathcal{J}_\theta^\top(f_{\theta^*}(x_n))\nabla_{f_{\theta^*}(x_n)}\ell(f_\theta(x_n), \tilde{y}_{n,m})\nabla_{f_{\theta^*}(x_n)}^\top\ell(f_\theta(x_n), \tilde{y}_{n,m})\mathcal{J}_\theta(f_{\theta^*}(x_n))\,v
    $$

In the latter, $\tilde{y}_{n,m}$ are labels sampled from the likelihood induced by the loss function: $\tilde{y}_{n,m} \sim e^{-\ell(f_\theta(x_n), y)}$

## Curvature estimators/approximations

For all curvature-vector products, the following methods are supported for approximating and transforming them into a weight space covariance matrix-vector product:

- `CurvApprox.FULL` denses the curvature-vector product into a full matrix. The posterior function is then given by

    $$
    (\tau, \mathcal{C}) \mapsto \left[ v \mapsto \left(\textbf{Curv}(\mathcal{C}) + \tau I \right)^{-1} v \right].
    $$

- `CurvApprox.DIAGONAL` approximates the curvature using only its diagonal, obtained by evaluating the curvature-vector product with standard basis vectors from both sides. This leads to:

    $$
    (\tau, \mathcal{C}) \mapsto \left[ v \mapsto \left(\text{diag}(\textbf{Curv}(\mathcal{C}) + \tau I \right)^{-1}v  \right].
    $$

- **Low-Rank** employs either a custom Lanczos routine (`CurvApprox.LANCZOS`) or a variant of the LOBPCG algorithm (`CurvApprox.LOBPCG`). These methods approximate the top eigenvectors $U$ and eigenvalues $S$ of the curvature via matrix-vector products. The posterior is then given by a low-rank plus scaled diagonal:

    $$
    (\tau, \mathcal{C}) \mapsto \left[ v \mapsto \left(\big[U S U^\top\big](\mathcal{C}) + \tau I \right)^{-1} v \right].
    $$

## Main computational scaffold

Model-based estimation and estimation from an existing matrix-vector product
have separate entry points:

- `laplax.api.estimate_curvature_from_model` receives the model, parameters,
  data, loss, and approximation choice. For KFAC it constructs the factors
  directly; for the other methods it constructs a GGN MVP and calls the
  MVP-based estimator.
- `laplax.curv.estimate_curvature_from_mv` receives an existing curvature MVP
  and builds a full, diagonal, low-rank, or registered custom representation.
  `laplax.curv.estimate_curvature` remains a compatibility alias with the same
  MVP-based signature. The old import from `laplax.api` also remains available.
- `laplax.curv.set_posterior_fn` receives a completed curvature representation
  and returns a function that maps prior arguments to a posterior.
- `laplax.curv.create_posterior_fn` combines `estimate_curvature_from_mv`
  and `set_posterior_fn`. It remains an MVP-based convenience function.

### KFAC through the model-based API

KFAC currently supports squared-error GGN for dense MLPs without weight sharing,
with separate matrix-weight and optional bias leaves. Supply one complete batch
as a dictionary or an `(inputs, targets)` pair. Data loaders and other losses
are not yet supported. The posterior currently supports a scalar Gaussian prior.

**KFAC does not support dense layers inside `jax.lax.scan`**, even when each
layer has separate parameter leaves. For a fixed number of layers, use a Python
`for` loop over the layer parameters so JAX traces each layer separately.
Before preparing the posterior, KFAC checks that every parameter leaf appears
in exactly one curvature block. A `ValueError` lists the paths of any missing
or repeated leaves.

The model's final output must follow the convention selected by `vmap_over_data`:

- `True` (default): supply a single-example model returning `(C,)` or a scalar
  `()`. Laplax vectorizes it over examples.
- `False`: supply an already-batched model returning `(N, C)`, with **batch
  axis 0**. Scalar regression may return either `(N, 1)` or `(N,)`.

Here `N` is the number of examples and `C` is the number of output components
per example. The KFAC tracer expands batched scalar predictions from `(N,)` to
`(N, 1)` before constructing the pullback, so stored predictions and pullback
seeds consistently have shape `(N, C)`. This does not change the original model's
return shape. Multi-output predictions must still have shape `(N, C)` after
batching; other output shapes are not automatically flattened or transposed.
Wrap a model returning `(C, N)` to return its transpose. Supported internal dense-layer arrays
may have different batch axes: the tracer records and normalizes those axes.
Examples must be processed independently, without interactions across the batch.

Each layer block includes its weights and biases together, using an augmented
activation with a constant component. Consequently, weight-bias cross terms are
retained. Laplace-Torch's BackPACK backend instead uses separate weight and bias
blocks; matching data and priors alone does not make these two approximations equal.

The data curvature represents summed, unhalved squared error. To match a Gaussian
likelihood with observation variance `noise_variance`, use the existing posterior
data multiplier `sigma_squared=1 / (2 * noise_variance)` in `prior_arguments`.
Despite its name, `sigma_squared` multiplies curvature in the current Laplax API.

```python
from laplax.api import laplace
from laplax.enums import CurvApprox, LossFn

posterior_fn, curvature = laplace(
    model_fn,
    params,
    {"input": inputs, "target": targets},
    loss_fn=LossFn.MSE,
    curv_type=CurvApprox.KFAC,
)
posterior = posterior_fn({"prior_prec": 1.0})
cov_mv = posterior.cov_mv(posterior.state)
scale_mv = posterior.scale_mv(posterior.state)
```

These operators accept parameter-shaped PyTrees. KFAC's factor eigensystems
are prepared once and reused when the prior changes. `curv_mv_jit` applies
only to MVP-based estimators.

KFAC already sums curvature over the complete batch. Leave `num_curv_samples`
and `num_total_samples` at their defaults of 1, or set both to the batch size.
Unequal or nonpositive counts raise a `ValueError` before tracing the model.

### laplax.api.estimate_curvature_from_model
::: laplax.api.estimate_curvature_from_model

### laplax.curv.estimate_curvature_from_mv
::: laplax.curv.estimate_curvature_from_mv

### laplax.curv.estimate_curvature
::: laplax.curv.estimate_curvature

### laplax.curv.set_posterior_fn
::: laplax.curv.set_posterior_fn

### laplax.curv.create_posterior_fn
::: laplax.curv.create_posterior_fn
