"""Cross-check fitted EW variances against pandas, FactorLasso and a weighted design."""

import factorlasso as fl
import numpy as np
import pandas as pd
import pytest
import qis

import factormodels as fm


SPAN = 36


@pytest.fixture
def panel():
    """Monthly prices include a starting level before the first asset return."""
    rng = np.random.default_rng(411)
    dates = pd.date_range("2012-01-31", periods=145, freq="ME")
    steps = rng.normal(0.003, 0.03, (144, 3))
    prices = pd.DataFrame(
        100 * np.exp(np.vstack([np.zeros(3), steps.cumsum(axis=0)])), index=dates, columns=["A", "B", "C"]
    )
    fund = steps @ np.array([0.75, -0.5, 0.3]) + rng.normal(0.002, 0.01, len(steps))
    returns = pd.DataFrame({"Fund": fund}, index=dates[1:])
    estimator = fm.FactorCovarEstimator(
        lasso_model=fl.LassoModel(
            model_type=fl.LassoModelType.LASSO, span=SPAN, demean=True, reg_lambda=1e-5, solver="CLARABEL"
        ),
        factor_returns_freq="ME",
        factor_covar_span=SPAN,
    )
    return prices, returns, estimator


def test_fitted_factor_covariance_matches_pandas(panel):
    """The fit uses every observed factor return and annualises exactly once."""
    prices, returns, estimator = panel
    fitted = estimator.fit_current(prices, {"ME": returns}, cutoff=prices.index[-1])
    changes = np.log(prices).diff().iloc[1:]
    expected = changes.ewm(span=SPAN).cov().loc[fitted.cutoff] * 12
    pd.testing.assert_frame_equal(fitted.factor_covariance, expected, rtol=1e-10, atol=0.0)


def test_late_start_and_gap_match_both_covariance_kernels(panel):
    """The fitted covariance uses the same observed rows as both centred kernels."""
    prices, returns, estimator = panel
    prices.iloc[:103, 2] = np.nan
    prices.iloc[119:122, 1] = np.nan
    changes = np.log(prices).diff().iloc[1:].to_numpy()
    expected = fl.compute_ewm_covar(changes, span=SPAN, mean_adj_type="ewma")
    direct = qis.compute_ewm_covar_tensor(changes, span=SPAN, mean_adj_type=qis.MeanAdjType.EWMA)[-1]
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(direct, expected, rtol=0, atol=1e-12)
    fitted = estimator.fit_current(prices, {"ME": returns}, cutoff=prices.index[-1])
    np.testing.assert_allclose(fitted.factor_covariance / 12, expected, rtol=0, atol=1e-12)


def test_fit_variances_use_weighted_design(panel):
    """Reconstruct the divisor with a linear solve on the active design and intercept."""
    prices, returns, estimator = panel
    fitted = estimator.fit_current(prices, {"ME": returns}, cutoff=prices.index[-1])
    beta = fitted.loadings.loc["Fund"]
    active = beta[beta != 0]
    assert len(active) > 0
    # The regression samples prices on the response index before differencing.
    changes = np.log(prices.loc[returns.index, active.index]).diff().dropna()
    y = returns.loc[changes.index, "Fund"]
    errors = (y - changes @ active).to_numpy()
    weights = (1 - 2 / (SPAN + 1)) ** np.arange(len(y) - 1, -1, -1)
    errors = errors - np.average(errors, weights=weights)
    design = np.column_stack((np.ones(len(y)), changes))
    gram = design.T @ (weights[:, None] * design)
    squared = design.T @ (weights[:, None] ** 2 * design)
    trace = np.trace(np.linalg.solve(gram, squared))
    residual = weights @ (errors**2) / (weights.sum() - trace)
    stats = fitted.fit_statistics.loc["Fund"]
    np.testing.assert_allclose(stats["residual_var"], 12 * residual, rtol=1e-10, atol=0)


def test_response_variance_uses_the_observed_regression_history(panel):
    """The first response lacks a preceding regression price and contributes no weight."""
    prices, returns, estimator = panel
    fitted = estimator.fit_current(prices, {"ME": returns}, cutoff=prices.index[-1])
    y = returns["Fund"].iloc[1:]
    expected = y.ewm(span=SPAN).var().iloc[-1] * 12
    np.testing.assert_allclose(fitted.fit_statistics.loc["Fund", "ewma_var"], expected, rtol=1e-10, atol=0)


def test_variance_convention_is_specific_to_fits(panel):
    """Supplied moments have no inferred estimator provenance."""
    prices, returns, estimator = panel
    fitted = estimator.fit_current(prices, {"ME": returns}, cutoff=prices.index[-1])
    supplied = fm.snapshot_from_moments(
        fitted.loadings, fitted.factor_covariance, fitted.fit_statistics["residual_var"], date=fitted.cutoff
    )
    assert "variance_convention" not in supplied.provenance
    assert fitted.provenance["variance_convention"] == "ew_reference"


def test_centered_equity_fx_moments_match_pandas(panel):
    """The annual joint estimate uses cutoff means for the full input panel."""
    from factormodels.estimation.equity_fx import _moments

    prices, returns, _ = panel
    data = np.log(prices).diff().iloc[1:].join(returns)
    spec = fm.EquityFxRiskSpec(
        "ME", "joint_reestimate", window=len(data), min_observations=30,
        estimator="ewma", span=SPAN, mean_adjustment="ewma",
    )
    expected = data.ewm(span=SPAN).cov().loc[data.index[-1]] * 12
    pd.testing.assert_frame_equal(_moments(data, spec), expected, rtol=1e-10, atol=0.0)


@pytest.mark.parametrize("mode", [fl.LassoModelType.LASSO, fl.LassoModelType.RIDGE])
def test_unobserved_factor_is_inactive_only_until_inception(panel, mode):
    """Keep the original axes and reactivate a factor without using future returns."""
    prices, returns, _ = panel
    start = pd.Timestamp("2020-12-31")
    end = pd.Timestamp("2021-03-31")
    prices.loc[:start, "B"] = np.nan
    estimator = fm.FactorCovarEstimator(
        lasso_model=fl.LassoModel(model_type=mode, span=SPAN, reg_lambda=1e-5),
        factor_returns_freq="ME", factor_covar_span=SPAN,
    )
    rolling = estimator.fit_rolling(
        prices, {"ME": returns}, time_period=qis.TimePeriod(start, end), rebalancing_freq="QE"
    )
    early, late = rolling.snapshots[start], rolling.snapshots[end]
    assert early.loadings.columns.equals(prices.columns)
    assert early.loadings.loc["Fund", "B"] == 0
    assert (early.loadings.loc["Fund", ["A", "C"]] != 0).all()
    assert early.factor_covariance.loc["B"].eq(0).all()
    assert early.factor_covariance["B"].eq(0).all()
    observed = np.log(prices.loc[:start, ["A", "C"]]).diff().iloc[1:]
    expected = observed.ewm(span=SPAN).cov().loc[start] * 12
    pd.testing.assert_frame_equal(early.factor_covariance.loc[["A", "C"], ["A", "C"]], expected, rtol=1e-10, atol=0)
    assert early.fit_statistics.loc["Fund", "residual_var"] > 0
    assert late.factor_covariance.loc["B", "B"] > 0
    assert late.loadings.loc["Fund", "B"] != 0
    direct = estimator.fit_current(prices.loc[:end], {"ME": returns.loc[:end]}, cutoff=end)
    pd.testing.assert_frame_equal(late.loadings, direct.loadings, check_exact=True)
    pd.testing.assert_frame_equal(late.asset_covariance, direct.asset_covariance, check_exact=True)


def test_inactivity_preserves_explicit_exclusions_and_supplied_covariance(panel):
    """A fixed covariance bypasses estimation, while the regression still respects inception."""
    prices, returns, _ = panel
    prices["B"] = np.nan
    exclusions = pd.Series({"Fund": "C"})
    model = fl.LassoModel(model_type=fl.LassoModelType.LASSO, span=SPAN, reg_lambda=1e-5, excluded_factors=exclusions)
    estimator = fm.FactorCovarEstimator(lasso_model=model, factor_returns_freq="ME", factor_covar_span=SPAN)
    date = prices.index[-1]
    matrix = pd.DataFrame(0.01 * np.eye(3), index=prices.columns, columns=prices.columns)
    supplied = fm.DatedFactorCovariance(matrix, date, date)
    result = estimator.fit_current(prices, {"ME": returns}, cutoff=date, factor_covariance=supplied)
    pd.testing.assert_frame_equal(result.factor_covariance, matrix, check_exact=True)
    assert result.loadings.loc["Fund", ["B", "C"]].eq(0).all()
    assert result.loadings.loc["Fund", "A"] != 0
    assert result.fit_statistics.loc["Fund", "residual_var"] > 0
    pd.testing.assert_series_equal(model.excluded_factors, pd.Series({"Fund": "C"}))


def test_one_return_is_distinct_from_no_returns(panel):
    """Only a wholly unobserved factor receives a zero row in the estimated matrix."""
    from factormodels.estimation._preparation import estimate_factor_covariance

    prices, _, _ = panel
    prices["B"] = np.nan
    prices.iloc[:-2, 2] = np.nan
    matrix = estimate_factor_covariance(prices, returns_freq="ME", span=SPAN, apply_an_factor=False)
    assert matrix.loc["B"].eq(0).all()
    assert matrix["B"].eq(0).all()
    assert np.isnan(matrix.loc["C", "C"])
    assert np.isnan(matrix.loc["A", "C"])
    assert matrix.loc["A", "A"] > 0
