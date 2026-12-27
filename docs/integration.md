---
myst:
  html_meta:
    description: >-
      Consume a completed factormodels model downstream: export to a qis RiskModel and hand the fitted covariance to optimalportfolios without refitting.
---

# Consume a completed model

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-10-18](https://github.com/ArturSepp/FactorModels/commit/91f424eeabc1cd99880aef829feb6af9c61b046b)*

Implemented in [FactorModels](https://github.com/ArturSepp/FactorModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff).

The [composed runnable example](https://github.com/ArturSepp/FactorModels/blob/main/examples/downstream_handoff.py)
fits a synthetic model, supplies covariance and explicitly chosen alphas to OP,
then uses QIS to inspect the accepted portfolio's annual tracking error. Install
OP explicitly; the FM library has no optimiser dependency. The example is
supported with **FM 0.3.0 and OP 9.0.1** (or later compatible releases):

```console
python -m pip install "factormodels>=0.3.0" "optimalportfolios>=9.0.1"
python examples/downstream_handoff.py
```

Run the script from the matching FactorModels source checkout; examples are not
installed with the library. It imports `OpportunityModel` and `solve_opportunity`
from `optimalportfolios.optimization.opportunity`, available in the published
[OP 9.0.1 release](https://pypi.org/project/optimalportfolios/9.0.1/). This is a
verified support floor, not a claim about the first release of each symbol.
The example uses CLARABEL and does not require OP's optional `riskbudget` or
`exact` extras. No runtime fallback to the historical `optimalportfolios.matf`
module is supplied.

| Package boundary | Completed object passed onward |
|---|---|
| FL → FM | Fitted statistical state and covariance containers; FM retains diagnostics and conventions |
| FM → OP | Selected annual asset covariance, supplied alphas and optional prepared factor/uncertainty inputs |
| FM → QIS | Existing `qis.RiskModel` from `snapshot.to_risk_model()` |
| FM → PrivateAssets | Loadings of one asset as a labelled Series; no covariance |
| OP → QIS | Accepted labelled weights, benchmark, dates and supplied risk model |
| FM → method report | Completed GLS/CMA/covariance result; rendering does not refit |

The example checks solver acceptance, unit exposure, nonnegative weights and a
4% annual tracking-error constraint. Failure remains an explicit solver result,
not a replacement portfolio. Its returned `solution`, `portfolio`, `risk_model`
and scalar `tracking_error` are inspectable after the producer finishes.

Total covariance includes the selected full residual block. Existing QIS native
stress/decomposition limitations remain: a diagonal-reference view must be
explicitly requested and labelled; unsupported native-point stress coordinates
are not silently converted to percent. General stress, backtesting and portfolio
reports belong to QIS. Method-specific factor reports remain in FM and use its
plotting primitives. No new QIS API is introduced here.

## PrivateAssets

[PrivateAssets](https://github.com/ArturSepp/privateassets) does not import
FactorModels. Install both `factormodels` and `privateassets[factors]` in the
calling workflow.

Fit the snapshot at the ledger's last reporting date using the same factor
levels you pass to `estimate_matf_alpha` as `factor_levels`. Use the return
series whose exposures you want to estimate as the response. For the panel
itself, use `MatfResult.unsmoothed_returns`, labelled `PE` below. Pass
`snapshot.loadings.loc[asset]` as `beta` to price the panel with those loadings.

Leave `sigma_by_period` unset so PrivateAssets requests quarterly covariance
matrices from [FactorLasso](https://github.com/ArturSepp/factorlasso) using
the same factor levels. Snapshot covariances are annual, while
`sigma_by_period` requires quarterly units. Snapshots begin only when the
asset can be fitted, so a vintage that starts before the first available
matrix can remain unpriced.

The FactorModels tests do not run this example because FactorModels does
not install `privateassets`.

```python
from factorlasso import LassoModel
from factormodels import FactorCovarEstimator
from privateassets.matf import estimate_matf_alpha

first = estimate_matf_alpha(cf=cf, navs=navs, factor_levels=factor_levels, rf_rate=rf_rate)
asset_returns = first.unsmoothed_returns.rename("PE").to_frame()

estimator = FactorCovarEstimator(lasso_model=LassoModel(span=36), factor_returns_freq="ME", factor_covar_span=60)
snapshot = estimator.fit_current(factor_levels, {"QE": asset_returns}, cutoff=asset_returns.index[-1])

result = estimate_matf_alpha(cf=cf, navs=navs, factor_levels=factor_levels, rf_rate=rf_rate,
                             beta=snapshot.loadings.loc["PE"])
```
