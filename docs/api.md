---
myst:
  html_meta:
    description: >-
      Fit a factor model in Python, inspect asset loadings and covariance, and infer factor risk premia. Find FactorModels API signatures and a runnable example.
---

# Python factor model API for loadings, covariance and risk premia

<a id="canonical-numerical-api"></a>

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-10-18](https://github.com/ArturSepp/FactorModels/commit/2e23f5a9334fe2c44a5acfa028e0ac3e368f93a0)*

Implemented in [FactorModels](https://github.com/ArturSepp/FactorModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff).

## Core API

From 0.9.0, use `from factormodels.api import CORE_API` to look up entry points
by workflow. Each group contains the names you can import from `factormodels`.
The last group covers factor premia and capital market assumptions (CMA).

- **Factor definitions and construction** includes `Factor`, `FactorFamily`, `VolTargetPolicy`,
  `RiskFactors`, `FactorModelSpec`, `assemble_factor_model`, `build_factor_panel`,
  `compute_beta_loading_signs`.
- **Estimation** includes `FactorCovarEstimator`, `DatedFactorCovariance`.
- **Fitted model** includes `FactorModelSnapshot`, `RollingFactorModel`,
  `snapshot_from_moments`, `prepare_snapshot_diagnostics`, `estimate_historical_alpha`,
  `build_risk_model`, `write_model_archive`, `read_model_archive`.
- **Factor premia and CMA audit** includes `infer_factor_premia`, `annual_arithmetic_from_log`,
  `CmaDiagnosticInputs`, `compute_cma_diagnostics`.

## Research API

These root exports accompany research in progress. A methodology article
and a runnable example will follow when the paper has a venue. The owning
modules group the functions and result types by question.

- `gls_diagnostic.sharpe_accounting` includes `CompletionResult`, `CompletionStatus`,
  `achievable_sharpe2`, `ceiling_premium_correlation_split`, `completion_sharpe2`,
  `factor_ceiling`, `fixed_exposure_fpir`, `fpir`, `holdings_decomposition`, `hurdle_premia`,
  `ir_bound`, `overlay_value`, `partial_overlay_value`, `tangency_access_split`.
- `gls_diagnostic.universe_diagnostics` includes `subset_dispersion`,
  `dispersion_concentration`, `removal_diagnostics`, `bundle_removal_diagnostics`,
  `compare_universe_dispersion`, `sample_universe_dispersion`.
- `gls_diagnostic.opportunity` includes `FactorOpportunityModel`, `alpha_dispersion`,
  `factor_access_metrics`, `candidate_access_gain`, `portfolio_opportunity_metrics`.
- `gls_diagnostic.alpha_uncertainty` includes `alpha_uncertainty_metrics`,
  `removal_uncertainty`, `fixed_portfolio_alpha_interval`.
- `gls_diagnostic.residual_opportunity` includes `ResidualOpportunity`,
  `compute_residual_opportunity`.

## Fit a model from synthetic data

From a [source checkout](https://github.com/ArturSepp/FactorModels), fit a model
to two synthetic factor histories and four asset price series. The example
calls `FactorCovarEstimator.fit_current` and returns a `FactorModelSnapshot`.
Print its asset-by-factor loadings and annual asset log-return covariance:

```python
from examples.reference_workflows import inspect_fit, synthetic_prices

factor_prices, asset_prices = synthetic_prices()
snapshot = inspect_fit(factor_prices, asset_prices)["snapshot"]
print(snapshot.loadings)
print(snapshot.asset_covariance)
```

## Choose an entry point

Browse the [Python API signatures and parameters](api_reference.md) or
[fit a rolling factor model from your own CSV files](rolling_factor_covar_from_csv.md).
The package root lists the public names in `factormodels.__all__`.

Start with `FactorCovarEstimator.fit_current` or `.fit_rolling` and
`FactorModelSnapshot` to estimate and inspect a model from DataFrames. `assemble_factor_model` and
`build_factor_panel` construct factor histories, and `FactorCovarEstimator`
exposes current and rolling estimation. `build_risk_model` exports a risk view.

For forecast analysis, use `infer_factor_premia`, `CmaDiagnosticInputs` and
`compute_cma_diagnostics` with explicit compatible units. The remaining premia,
identification, uncertainty and opportunity functions expose advanced analyses
with their own conditional assumptions. This grouping guides discovery within
the same public API. It does not change exports or imply a separate stability
guarantee. This guide includes the equity/FX and SIMPLE payoff research additions; minor releases in the 0.x
series can require migration, as the [changelog](https://github.com/ArturSepp/FactorModels/blob/main/CHANGELOG.md)
and [migration guide](migration.md) record.

## Monthly fund track records

FactorModels 0.7.0 compares the annual alpha of a fund across benchmarks on
identical months. It also shows how much of each monthly return the exposures
known at the opening could explain. Import the following names from `factormodels`.

| Operation | Inputs and result |
|---|---|
| `prepare_track_record_inputs` | Accepts `MonthlyReturns` for the fund, cash and named factors, a benchmark mapping, and optional `SnapshotHistory`. Returns a `PreparedTrackRecord` with the monthly calendar, source definitions and inclusion ledger. |
| `french_benchmarks` | Returns the ordered US CAPM, FF3, FF5 and FF5+Mom definitions. Each factor refers to a (panel, column) pair. FF3 and FF5 use the size series from their respective source files. Custom named benchmarks use the same mapping. |
| `fit_track_record_benchmarks` | Takes the prepared inputs and returns a `TrackRecordComparison` with annual alpha and its pointwise interval, adjusted R², residual volatility, factor coefficients, covariance matrices and the common sample. |
| `attribute_track_record` | Takes the same inputs and returns a `TrackRecordAttribution` with opening betas, monthly contributions, unexplained excess returns and dated coverage reasons. |
| `render_track_record_factsheet` | Writes the two completed results to a self-contained HTML file and returns its absolute path. Relative output filenames resolve under the configured output directory. |

### From monthly returns to a factsheet

For a market-only example, supply a CSV with `month,fund,cash,FF3.Mkt-RF`.
The following example assumes one USD share class, net fund returns, monthly
percentage inputs (1.0 means 1%) and a source file dated 14 February 2025.
Set the currency, units, fee basis and vintage to those of the actual file.

```python
import pandas as pd
import factormodels as fm

frame = pd.read_csv("monthly.csv", index_col="month", parse_dates=["month"])

def history(column, definition):
    return fm.MonthlyReturns(frame[column], currency="USD", unit="percent",
                             definition=definition, source="monthly.csv", vintage="2025-02-14")

data = fm.prepare_track_record_inputs(
    fund=history("fund", "total_return"), cash=history("cash", "cash_return"),
    share_class="Fund I", fee_basis="net",
    factors={("FF3", "Mkt-RF"): history("FF3.Mkt-RF", "excess_return")},
    benchmarks={"CAPM": fm.french_benchmarks()["CAPM"]}, attribution_benchmark="CAPM",
)
comparison = fm.fit_track_record_benchmarks(data)
attribution = fm.attribute_track_record(data)
output = fm.render_track_record_factsheet(comparison, attribution, "fund.html")
```

The response is the arithmetic fund total return less same-currency cash.
Each regression uses the intersection of all required inputs. Missing months
retain their calendar positions for Newey–West heteroskedasticity and
autocorrelation consistent (HAC) inference. The default minimum is 36 usable
months. Annual alpha is 12 times the monthly intercept. Its pointwise 95%
interval describes uncertainty for that benchmark.

Attribution uses the designated benchmark's own inputs. By default it fits
ordinary least squares over the preceding 60 calendar months, requiring 36
complete observations. Pass `training_vintages` as a mapping from release
timestamps to complete as-published prepared histories for a point-in-time fit.
With final histories alone, the report labels the estimate a *lagged historical
reconstruction*. For externally fitted exposures, pass `snapshots=SnapshotHistory(...)`
when preparing the inputs. Each snapshot needs its actual release time, matching
factor order and an arithmetic excess-return response.

The decision is inclusive at the prior calendar month-end. Its default clock is
midnight, configurable with `close_time`. A March fit published on 10 April first
applies to May. On each eligible month the fund return equals cash plus the sum
of factor contributions plus unexplained excess return. The annualised mean of
that unexplained return uses only eligible attribution months. The factsheet
shows both coverage counts and preserves gaps in its chart.

The [runnable example](https://github.com/ArturSepp/FactorModels/blob/main/examples/fund_track_record.py)
also generates a deterministic four-benchmark report without a CSV or network access.

## `factormodels.analytics.definitions`

- `RiskFactors`
- `FactorFamily`
- `VolTargetPolicy`
- `Factor`
- `FactorModelSpec`
- `DEFAULT_VOL_WARMUP_PERIOD`
- `assemble_factor_model`
- `normalise_factor_labels`

## `factormodels.analytics.construction`

- `build_factor_panel`
- `build_factor_catalogue_panel`
- `select_factor_prices`
- `compute_factor_nav`
- `compute_risk_factor_portfolio`
- `compute_live_strategic_weights`
- `compute_volatility_targeted_portfolio`
- `DEFAULT_RETURNS_FREQ`

## `factormodels.analytics.beta_constraints`

- `compute_beta_loading_signs`

The [construction guide](construction.md) states the completed definition/panel/constraint outputs and their downstream use. Catalogue and alias mappings are supplied by the caller; the library does not select a production model.

## GLS geometry, inference and Sharpe accounting

Exported by `factormodels.gls_diagnostic`. Canonical implementations live in
`geometry`, `inference`, `resolution`, `forecast_uncertainty`, `loading_stability`,
`residual_opportunity` and `sharpe_accounting`; validation and whitening are shared
below geometry and accounting.

- `GlsGeometry`
- `GlsPremiaResult`
- `GlsResolutionResult`
- `GlsUncertaintyScenario`
- `GlsLoadingStabilityResult`
- `ResidualOpportunity`
- `compute_gls_geometry`
- `compute_gls_resolution`
- `compute_gls_uncertainty`
- `compute_gls_reference_uncertainty`
- `compute_gls_adviser_disagreement`
- `compute_gls_provider_contrast`
- `compute_gls_loading_stability`
- `compute_gls_loading_stability_contrast`
- `summarize_gls_loading_stability`
- `compute_residual_opportunity`
- `infer_factor_premia`
- `factor_mimicking_portfolios`
- `gls_projector`
- `gls_split`
- `CompletionResult`
- `CompletionStatus`
- `achievable_sharpe2`
- `ceiling_premium_correlation_split`
- `completion_sharpe2`
- `factor_ceiling`
- `fixed_exposure_fpir`
- `fpir`
- `holdings_decomposition`
- `hurdle_premia`
- `ir_bound`
- `overlay_value`
- `partial_overlay_value`
- `tangency_access_split`

## CMA diagnostics and conditional inference

Exported by `factormodels.gls_diagnostic`; implementations live in
`cma_moments`, `cma_diagnostics`, `cma_identification` and `cma_inference`.

- `annual_arithmetic_from_log`
- `AdmissionPolicy`
- `CmaDiagnosticInputs`
- `CmaDiagnosticResult`
- `CmaDiagnosticSpec`
- `compute_cma_diagnostics`
- `without_admitted_alpha`
- `CmaIdentificationResult`
- `compute_cma_identification`
- `CmaConditionalGlsResult`
- `compute_conditional_gls_intervals`

`annual_arithmetic_from_log(mean, variance, annualization_factor=1.0)` returns the
labelled second-order mean
approximation A × (mean + variance / 2). Inputs are finite, identically labelled
log-moment Series at the same cadence; variance is nonnegative. Use A=1 for moments
already annualised. It does not transform covariance or convert a regression
intercept in isolation. See the [complete mean bridge](gls_factor_premia.md).

## `factormodels.estimation`

- `FactorCovarEstimator`
- `compose_snapshots`
- `prepare_residual_variant`

Version 0.6.0 adds explicit preparation of native completed results, including
asset selection, composition, lossless archives and cluster lineage. Consumers
using these operations require FactorModels 0.6.0 or later.
Composition currently supports compatible orthogonal blocks; a caller supplies
cash loading overrides, output memberships and the retained linkage source.
Residual variants use FL's canonical assembly and retained full-fit targets.
See [selection and composition in the completed model guide](completed_model.md).

## `factormodels.analytics.models`

- `DatedFactorCovariance`
- `FactorModelSnapshot`
- `RollingFactorModel`

`FactorModelSnapshot.loadings` and `.factor_covariance` return independent labelled
copies of the fitted tables. The existing `.asset_covariance` and
`.residual_covariance` retain the selected residual policy. These accessors perform
no estimation.

`snapshot.select_assets(assets)` and `rolling.select_assets(assets)` preserve
the caller's order and exact covariance submatrices. `rolling.at_or_before(date)`
returns the latest available fit with its original cutoff. Neither method refits.
`snapshot.rename_assets(mapping)` explicitly relabels the fitted asset axes,
including retained tree identities and targets, without changing their order or
numerical values. It rejects collisions with identities in the original fit.

## `factormodels.analytics.model_payloads`

- `model_to_payload`
- `model_from_payload`

These root exports provide the strict schema-1 plain-field contract for native
snapshots and rolling results. The payload retains pandas/NumPy fields; applications
choose a lossless file encoding. Missing fields and unsupported versions fail.

## `factormodels.analytics.model_archives`

- `write_model_archive`
- `read_model_archive`

The writer atomically creates a typed JSON/NumPy ZIP and returns its SHA-256.
`write_model_archive(path, model)` defaults to archive schema 1 for compatibility
with FM 0.6.0. Pass the keyword-only `schema=2` to compact the stored frames.
The reader detects either schema, verifies the supplied digest and reconstructs the complete result without
fitting or covariance assembly. Both snapshots and rolling models preserve
axes, dtypes, missing masks, categorical vocabularies and nested plain metadata.
The archive uses no pickle or dynamic class imports. Applications own paths,
workbook layouts and their artifact transactions.

## Repository teaching inputs

`synthetic_prices()` lives in `examples/reference_workflows.py`; it is excluded from the installed library.

This repository-only helper returns two
fresh deterministic DataFrames: factor NAVs and asset total-return prices.
It performs no fitting, downloading or saving. Prepare log returns with
`qis.to_returns(..., is_log_returns=True)` and pass the histories directly to
`FactorCovarEstimator`. See the [reference workflow](reference_workflows.md).

<a id="factormodels-estimation-results"></a>

## Explicit adapters and diagnostic preparation

These public operations are available from `factormodels` and
`factormodels.estimation` in 0.3.0. Their `_results` implementation module is private:

- `snapshots_from_factorlasso`
- `snapshot_from_moments`
- `estimate_historical_alpha`
- `prepare_snapshot_diagnostics`

`PreparedSnapshotDiagnostics` is exported from the root and `analytics.models`.
It contains a copied table, cutoff, alpha settings, source and availability.
Reports consume this payload explicitly. Supplied moments do not invent fit evidence.

## `factormodels.analytics.risk`

- `build_risk_model`

## Completed model contract

The [completed-output guide](completed_model.md) describes actual fields, defensive copies of
pandas contents, supported inspection/export and the exact point at which fitting
is finished. [Reference workflows](reference_workflows.md) run without providers.

`FactorCovarEstimator.fit_current` requires `cutoff` and returns a `FactorModelSnapshot`; `fit_rolling` returns `RollingFactorModel`. Fit statistics, residual histories and diagnostic fields are owned by FM; `.data` was removed in 0.3.0. The selected total/residual covariance and native-factor metadata travel with the result. Export through `.to_risk_model()` or `build_risk_model` for existing QIS consumers. The risk view does not replace the complete fit.

Current fitting clips all historical inputs before estimation and does not mutate the caller’s FL configuration. `DatedFactorCovariance` declares upstream observation/availability dates; it is rejected when unavailable at the cutoff. Supplied dates are provenance declarations, not independently verified publication evidence.

GLS/CMA results condition on their supplied loadings/error model. Their intervals do not automatically include estimated-loading uncertainty or future-return risk. Correlated residual covariance is preserved in total risk; a diagonal-reference decomposition must be explicitly requested and labelled.

## `factormodels.analytics.portfolio_context`

- `prepare_portfolio_context`

The returned dictionary completes the risk/table handoff for a downstream portfolio
result. Pass `diagnostics=prepare_snapshot_diagnostics(snapshot, alpha_span=...)`
when historical alpha is needed. Without that payload the context remains span-free.
It contains no optimiser object and performs no portfolio solve.

## `factormodels.estimation.cluster_scores`

- `extract_rolling_clusters`
- `prepare_cluster_scores`
- `prepare_cluster_labels`
- `prepare_cluster_lineage`
- `prepare_cluster_fingerprints`

Completed mappings and pooled score panels can be consumed independently of the
fitted model. Scoring preserves the supplied point-in-time cluster schedule.
Lineage labels are descriptive full-history FL outputs returned as a plain
dates-by-assets table; they are not causal trading signals.
`prepare_cluster_lineage` exposes the full FL statistical report, including
membership panels and classification, without retaining fitted FL containers.
`prepare_cluster_fingerprints` returns owned plain fields for research matching
sweeps. Both preserve FL's raw residual-variance convention for descriptive
fingerprints independently of the selected portfolio covariance policy.

## Opportunity and alpha uncertainty

Exported by `factormodels.gls_diagnostic`; implementations live in
`opportunity`, `alpha_uncertainty` and `universe_diagnostics`.

- `FactorOpportunityModel`
- `alpha_dispersion`
- `factor_access_metrics`
- `candidate_access_gain`
- `portfolio_opportunity_metrics`
- `alpha_uncertainty_metrics`
- `removal_uncertainty`
- `fixed_portfolio_alpha_interval`
- `subset_dispersion`
- `dispersion_concentration`
- `removal_diagnostics`
- `bundle_removal_diagnostics`
- `compare_universe_dispersion`
- `sample_universe_dispersion`

Construct with `FactorOpportunityModel.from_snapshot(snapshot, alpha)` or explicit
`betas`, raw `residual_variances`, `factor_covariance`, `alpha`, `date` and keyword-only
`residual_covariance`, `asset_covariance`, `raw_diagonal_reference_covariance`.
These matrices are prepared before GLS diagnostics; the constructor never assembles risk.
`FactorOpportunityModel.optimisation_inputs()` produces copied labelled arrays;
`model.prepare_alpha_covariance(...)` prepares the chosen objective's estimation covariance;
it is a method of `FactorOpportunityModel`, not a root-level function.
Statistical result tables remain FM outputs. Constrained portfolio solving is a
separate OP call. GLS diagnostics retain the stated diagonal-residual reference
geometry even when the selected full covariance includes residual correlation.

## Method reports

Report entry points live in `factormodels.reports`, rather than the root export list:

| Import module | Entry points and completed inputs |
|---|---|
| `factormodels.reports.covariance` | `plot_covariance_snapshot(snapshot, diagnostics=prepared)` and `run_rolling_covar_report(rolling, diagnostics=by_date)` require explicitly prepared diagnostics; neither fits a model. |
| `factormodels.reports.cma_diagnostics` | `render_cma_diagnostics(result, output_path, ...)` renders a completed `CmaDiagnosticResult`. |
| `factormodels.reports.cma_inference` | `CmaInferenceView`, `CmaInferenceReport`, `validate_cma_inference_report` and `render_cma_inference` consume completed audits and explicitly selected inference scenarios. |

The [covariance example](factor_covariance_hcgl.md) shows preparation by cutoff;
the [CMA guide](cma_diagnostics.md) describes report inputs and persistence.
Inspect exact callable signatures and full docstrings in the installed version
with `help(...)`, for example `help(FactorCovarEstimator.fit_current)` after
importing `FactorCovarEstimator` from `factormodels`.

## Local paths

`get_paths` reads YAML settings. `get_resource_path` resolves input storage;
`get_output_path` creates and resolves output storage. See the
[local path configuration](reference_workflows.md).

The root and `factormodels.utils` also export `resolve_resource_path`,
`resolve_output_path` and `create_output_directory`. Resolution does not create
directories; `create_output_directory` creates a fresh directory and rejects an
existing destination. Absolute paths bypass settings, while relative names use
the configured roots. CMA renderers share an internal atomic PDF writer that
preserves an existing report on failure and closes their generated figures.

## `factormodels.estimation.equity_fx`

- `EquityFxRiskSpec`: explicit cadence, common-sample moments, local-block and cross-block policies.
- `EquityFxRiskSnapshot`: owned joint moments, full/ablated asset covariance and QIS risk export.
- `build_currency_exposure`: opening quote-currency incidence times one minus the additional hedge.
- `augment_equity_fx_model`: augment a completed local model without silently replacing its residual policy.

See [Equity FX risk](equity_fx_risk.md) for native coordinates, PSD compatibility,
nonlinear-error validation and the executable offline example.


## `factormodels.estimation.equity_payoff`

Research-only exact SIMPLE-payoff assembly, separately from the local LOG approximation above:

- `EquityPayoffRiskSpec`: one cadence, complete sample, centering and moment kernel.
- `EquityPayoffRiskSnapshot`: full joint moments, fixed-H forecast and dated-H historical covariance.
- `build_funded_currency_exposure`: opening incidence times local cash gross growth minus hedge.
- `compute_payoff_factor_returns`: arithmetic baskets with explicit opening-notional weight panels.
- `assemble_equity_payoff_risk`: full covariance of translated excess responses and FX payoffs,
  retaining factor/residual, factor/FX and residual/FX cross covariance.

`FactorCovarEstimator(asset_return_type="simple_payoff", ...)` fits prepared arithmetic
responses on a single common factor/response/residual cadence. The default remains `"log"`.
The coordinate is recorded in the completed snapshot and checked by payoff assembly.
See [Equity FX risk](equity_fx_risk.md) and the executable
[payoff example](https://github.com/ArturSepp/FactorModels/blob/main/examples/equity_payoff_risk.py).
