---
myst:
  html_meta:
    description: >-
      Load factor and asset prices from CSV files, fit a Python factor model at each quarter-end and retrieve annual asset covariance matrices by date.
---

<a id="supplied-six-file-bundles"></a>

# Fit a rolling factor model from CSV files in Python

<a id="factor-estimation-from-supplied-csvs"></a>

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-10-18](https://github.com/ArturSepp/FactorModels/commit/91f424eeabc1cd99880aef829feb6af9c61b046b)*

Implemented in [FactorModels](https://github.com/ArturSepp/FactorModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff).

Start with two CSV files containing monthly USD total-return prices. To fit one
current snapshot at the last factor date, run the [reference script](../examples/reference_workflows.py)
from the repository root. Relative input paths resolve under the configured
`RESOURCE_PATH`. You can also pass absolute paths.

```console
python examples/reference_workflows.py --factor-prices factors.csv --asset-prices assets.csv --fit
```

For a **rolling fit**, the following Python example uses the same files. It fits
at quarter-ends in the final year of the common history, using earlier observations
for warmup. Supply positive prices in date order with enough preceding history
to estimate the loadings and covariance.

```python
import numpy as np
import pandas as pd
import qis
from factorlasso import LassoModel, LassoModelType
from factormodels import FactorCovarEstimator
from factormodels.utils.local_path import resolve_resource_path

factor_prices = pd.read_csv(resolve_resource_path("factors.csv"), index_col=0, parse_dates=True)
asset_prices = pd.read_csv(resolve_resource_path("assets.csv"), index_col=0, parse_dates=True)
asset_returns = qis.to_returns(
    asset_prices, freq="ME", is_log_returns=True, drop_first=False, ffill_nans=False,
).replace(0.0, np.nan)

estimator = FactorCovarEstimator(
    lasso_model=LassoModel(
        model_type=LassoModelType.LASSO, span=36, warmup_period=6,
        reg_lambda=1e-5, solver="CLARABEL",
    ),
    factor_returns_freq="ME", factor_covar_span=36,
    rebalancing_freq="QE", residual_type="orthogonal",
)
end = min(factor_prices.index.max(), asset_prices.index.max())
rolling = estimator.fit_rolling(
    risk_factor_prices=factor_prices, asset_returns_dict={"ME": asset_returns},
    assets=list(asset_prices.columns),
    time_period=qis.TimePeriod(end - pd.DateOffset(years=1) + pd.Timedelta(days=1), end),
)
covariances = rolling.covariances
latest = max(covariances)
print(latest.date(), covariances[latest])  # annual asset log-return covariance
```

<a id="one-explicit-schema"></a>

## Supplied histories

Both CSVs have a dated index and one numeric column per factor or asset. This
example requires monthly USD total-return NAVs/prices. Factor column order is
retained; asset columns determine the output asset order. It prepares decimal
log asset returns with `qis.to_returns(..., is_log_returns=True)`, preserves the
initial missing return, and treats exact zero returns as missing, then calls
`FactorCovarEstimator.fit_current` with an explicit cutoff. The example's LOG
factor configuration requires positive NAVs. Validate source quality and retain
the recipe, input units and source provenance yourself.

Relative CSV paths use YAML `RESOURCE_PATH`; an explicit `--output` uses
`OUTPUT_PATH`. Absolute paths retain their destination. See
[local path configuration](reference_workflows.md).
Loading alone never fits or writes. `--fit` estimates in memory; `--output`
exports model and eligible report tables to a new directory and refuses overwrite.

<a id="units-configuration-and-dates"></a>

## Configure the estimator explicitly

The [minimal example](../examples/minimal_model.py) demonstrates the complete
definition, construction, rolling estimation and covariance retrieval workflow.
Supply factor NAVs or declared native levels as `risk_factor_prices`, and prepared
decimal log asset returns as `asset_returns_dict`, keyed by cadence. Configure
`LassoModel` and `FactorCovarEstimator` in Python: factor-covariance frequency and
span, regression span and penalty, rolling cadence, coordinate map and selected
residual policy are explicit choices. For the retired six-file input format, see the [migration guide](migration.md).

`fit_current(..., cutoff=...)` returns a `FactorModelSnapshot`;
`fit_rolling(..., time_period=...)` returns a `RollingFactorModel` whose
`covariances` map is keyed by fitted dates. Earlier history remains available for
warmup; each fit truncates observations at its own cutoff. Covariance is annual
in the declared coordinates. Factor and asset total/excess bases must agree.
Input dates do not independently prove provider availability or publication delays.

<a id="load-fit-persist"></a>

## Currency preparation and persistence

For mixed currencies, hedging or excess-return preparation, use
`qis.FxRatesData.compute_fx_adjusted_returns(..., is_log_returns=True)` explicitly
before estimation. Supply the correct FX quote/rate conventions, currency labels,
hedge ratios, cash lag and observation cadences, and clip all preparation inputs
at the information cutoff. The USD price examples assume the inputs already share a currency and return basis.
See [QIS](https://github.com/ArturSepp/QuantInvestStrats) and its
[software citation](https://github.com/ArturSepp/QuantInvestStrats/blob/main/CITATION.cff).

The [QIS reference-currency conversion and excess-returns guide](https://github.com/ArturSepp/QuantInvestStrats/blob/main/docs/reference_currency_excess_returns.md)
owns the conversion and reference-cash calculation contract. Its
[USD/CHF worked example](https://github.com/ArturSepp/QuantInvestStrats/blob/main/docs/reference_currency_excess_returns.md#the-same-usd-asset-in-usd-and-chf-excess-returns-and-betas)
compares hedge ratios 0, 0.5 and 1 for the same asset against a fixed USD factor.
See also [why fully hedged payoffs can differ](https://github.com/ArturSepp/QuantInvestStrats/blob/main/docs/reference_currency_excess_returns.md#why-full-hedging-does-not-reproduce-the-usd-payoff-exactly)
and [why a mean excess-return difference alone does not change beta](https://github.com/ArturSepp/QuantInvestStrats/blob/main/docs/reference_currency_excess_returns.md#why-a-different-mean-excess-return-alone-does-not-change-beta).
The USD 100-to-110 illustration shows that an opening-principal hedge leaves FX
exposure on the investment gain. The beta identity uses equal-weight OLS with an
intercept on a common sample; it is a teaching example, not a claim of invariance
for every FactorModels estimator. Preserve the chosen factor basis, observation
sample, mean adjustment and regularisation when interpreting a fitted model.

Persist input tables with pandas or your application's storage layer. Retain
configuration and provenance separately. Result-table exports are inspectable
tables, not a fitted-object checkpoint format. See
[completed fields](completed_model.md) and [downstream usage](integration.md).
