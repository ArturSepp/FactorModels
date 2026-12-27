---
myst:
  html_meta:
    description: >-
      Find the FactorModels modules, formulas and examples for factor construction, covariance estimation, factor premia and capital market assumptions.
---

# FactorModels package map

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Implemented in [FactorModels](https://github.com/ArturSepp/FactorModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff).

Use the [core API](api.md) to choose a public entry point. The map below
locates the implementation of each method and the examples that run it.

## Subpackages and imports

The [architecture check](https://github.com/ArturSepp/FactorModels/blob/main/tools/check_architecture.py)
defines the allowed imports. Each subpackage may use its own modules
and the Python standard library. The table lists the other permitted imports.

| Subpackage | Responsibility | Other subpackages | External packages |
|---|---|---|---|
| `analytics` | Define factors, construct histories, store fitted models and export risk | `utils` | NumPy, pandas, qis |
| `estimation` | Prepare returns, fit loadings and covariance with FactorLasso and produce snapshots | `analytics`, `utils` | NumPy, pandas, qis, factorlasso |
| `gls_diagnostic` | Infer factor premia by generalised least squares (GLS) and audit capital market assumptions (CMA) | `analytics`, `utils` | NumPy, pandas, SciPy, qis |
| `reports` | Render model, covariance, forecast and track record reports | `gls_diagnostic`, `analytics`, `utils` | NumPy, pandas, qis, Matplotlib |
| `utils` | Resolve local settings, paths and package version | None | PyYAML (`yaml`) |

## Methods

The formulas use $B$ for asset loadings, $F$ for annual factor covariance,
$R$ for the selected annual residual covariance and $\Sigma$ for annual
asset covariance. In the GLS row, $\lambda$ holds factor premia, $w$ sets
the share of each alpha admitted to the forecast and $A$ is the number of
return periods per year. The example links open scripts in the source checkout.

| Method | Formula | Owning modules | Article | Example |
|---|---|---|---|---|
| Volatility-targeted basket factors | $l_f(t) = \sigma^{*}_f / \hat\sigma_f(t)$, NAV through `qis.backtest_model_portfolio` | `factormodels.analytics.definitions`, `factormodels.analytics.construction`, `factormodels.analytics.beta_constraints` | [construction](construction.md) | [`construct_factors.py`](https://github.com/ArturSepp/FactorModels/blob/main/examples/construct_factors.py) |
| Point-in-time loadings and covariance | $\Sigma = B F B^{\top} + R$, annual units, per-cadence regression spans | `factormodels.estimation.estimator`, `factormodels.analytics.models` | [factor covariance](factor_covariance_hcgl.md) | [`methods/factor_covariance_hcgl.py`](https://github.com/ArturSepp/FactorModels/blob/main/examples/methods/factor_covariance_hcgl.py) |
| Residual covariance policies | $R$ orthogonal, empirical, shrinkage, exposure-cluster or residual-cluster with `residual_shrinkage`, `residual_corr_weight`, `residual_var_weight` | `factormodels.estimation._residuals`, `factormodels.analytics.models`, `factormodels.analytics.risk` | [completed model](completed_model.md) | [`reference_workflows.py`](https://github.com/ArturSepp/FactorModels/blob/main/examples/reference_workflows.py) |
| GLS factor premia | $\mu^{excess} = B \lambda + w \odot \alpha$ solved by GLS with $R$ as weight; bridge $A\,(\bar r_{\log} + \tfrac{1}{2}\operatorname{Var}(r_{\log}))$ | `factormodels.gls_diagnostic.inference`, `factormodels.gls_diagnostic.cma_moments`, `factormodels.gls_diagnostic.forecast_uncertainty`, `factormodels.gls_diagnostic.loading_stability` | [GLS factor premia](gls_factor_premia.md) | [`gls_cma_workflow.py`](https://github.com/ArturSepp/FactorModels/blob/main/examples/gls_cma_workflow.py), [`methods/gls_factor_premia.py`](https://github.com/ArturSepp/FactorModels/blob/main/examples/methods/gls_factor_premia.py) |
| CMA audit and identification | forecast = loaded premia + admitted alpha + residual; implied squared Sharpe under $\Sigma$ | `factormodels.gls_diagnostic.cma_diagnostics`, `factormodels.gls_diagnostic.cma_identification`, `factormodels.gls_diagnostic.cma_inference`, `factormodels.reports.cma_diagnostics` | [CMA diagnostics](cma_diagnostics.md) | [`reference_workflows.py`](https://github.com/ArturSepp/FactorModels/blob/main/examples/reference_workflows.py) |
