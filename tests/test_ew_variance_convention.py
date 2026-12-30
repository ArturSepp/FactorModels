"""Cross-check fitted EW variances against pandas, FactorLasso and a weighted design."""

from dataclasses import replace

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


@pytest.mark.parametrize("method", ["centred", "in_sample_mse"])
def test_snapshot_residual_policy_and_annualisation(panel, method):
    """FM selects the policy on a copy and annualises the native FL moment once."""
    prices, returns, estimator = panel
    if method != "centred":
        estimator = replace(estimator, residual_variance_estimator=method)
    fitted = estimator.fit_current(prices, {"ME": returns}, cutoff=prices.index[-1])
    assert fitted.provenance["residual_variance_estimator"] == method
    assert fitted.provenance["variance_convention"] == "ew_reference"
    assert estimator.lasso_model.residual_variance_estimator == "weighted_hat_trace"
    x = qis.to_factor_returns(prices=prices.loc[returns.index], is_first_zero=False, drop_first=False, freq=None)
    model = estimator.lasso_model.copy(kwargs={"residual_variance_estimator": method})
    native = model.fit(x, returns).estimation_result_
    np.testing.assert_allclose(fitted.fit_statistics["residual_var"], 12 * native.residual_var, rtol=1e-10)


def test_centred_variance_reconstruction_on_common_grid(panel):
    """Compare fitted and observed annual variances with matching monthly spans and dates."""
    prices, _, estimator = panel
    rng = np.random.default_rng(411)
    changes = np.log(prices).diff().iloc[1:]
    returns = pd.DataFrame(
        changes.to_numpy() @ rng.normal(size=(3, 21)) + rng.normal(0, 0.03, (len(changes), 21)),
        index=changes.index, columns=[f"fund{i}" for i in range(21)],
    )
    model = fl.LassoModel(model_type=fl.LassoModelType.RIDGE, reg_lambda=0, span=SPAN, demean=True)
    estimator = replace(estimator, lasso_model=model)
    prices = prices.loc[returns.index]

    def median_ratio(config):
        snapshot = config.fit_current(prices, {"ME": returns}, cutoff=prices.index[-1])
        beta = snapshot.loadings.to_numpy()
        systematic = np.diag(beta @ snapshot.factor_covariance.to_numpy() @ beta.T)
        stats = snapshot.fit_statistics
        return np.median((systematic + stats["residual_var"]) / stats["ewma_var"])

    centred = median_ratio(estimator)
    hat = median_ratio(replace(estimator, residual_variance_estimator="weighted_hat_trace"))
    assert abs(centred - 1) < 0.05
    assert centred < hat


def test_fit_variances_use_weighted_design(panel):
    """Reconstruct the divisor with a linear solve on the active design and intercept."""
    prices, returns, estimator = panel
    estimator = replace(estimator, residual_variance_estimator="weighted_hat_trace")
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
def test_factor_stays_inactive_until_regression_warmup(panel, mode):
    """Keep the original axes and use only returns observed by each cutoff."""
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
    assert late.loadings.loc["Fund", "B"] == 0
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


def test_zero_and_one_return_give_zero_covariance(panel):
    """Both factors retain their axes until a centred estimate is available."""
    from factormodels.estimation._preparation import estimate_factor_covariance

    prices, _, _ = panel
    prices["B"] = np.nan
    prices.iloc[:-2, 2] = np.nan
    matrix = estimate_factor_covariance(prices, returns_freq="ME", span=SPAN, apply_an_factor=False)
    assert matrix.loc["B"].eq(0).all()
    assert matrix["B"].eq(0).all()
    assert matrix.loc["C"].eq(0).all()
    assert matrix["C"].eq(0).all()
    assert matrix.loc["A", "A"] > 0


_InceptionPanel = tuple[pd.DataFrame, dict[str, pd.DataFrame]]


@pytest.fixture
def inception_panel() -> _InceptionPanel:
    """New first trades in May 2018. Only B has exposure to it."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2012-01-31", periods=133, freq="ME")
    steps = rng.normal(0.003, 0.03, (132, 3))
    prices = pd.DataFrame(
        100 * np.exp(np.vstack([np.zeros(3), steps.cumsum(axis=0)])), index=dates, columns=["Equity", "Rates", "New"]
    )
    prices.loc[:"2018-04-30", "New"] = np.nan
    returns = pd.DataFrame({
        "A": 0.8 * steps[:, 0] + rng.normal(0, 0.01, 132),
        "B": 0.6 * steps[:, 1] + 0.5 * steps[:, 2] + rng.normal(0, 0.01, 132),
    }, index=dates[1:])
    return prices, {"ME": returns}


def _inception_estimator(
    mode: fl.LassoModelType = fl.LassoModelType.LASSO,
    warmup: int | None = 12,
) -> fm.FactorCovarEstimator:
    return fm.FactorCovarEstimator(
        lasso_model=fl.LassoModel(model_type=mode, span=SPAN, warmup_period=warmup, reg_lambda=1e-6),
        factor_returns_freq="ME", factor_covar_span=SPAN, rebalancing_freq="ME",
    )


def test_monthly_rolling_fit_through_inception(inception_panel: _InceptionPanel) -> None:
    """Every month has a snapshot, including the first quote and the first return."""
    prices, returns = inception_panel
    dates = pd.date_range("2018-04-30", "2019-07-31", freq="ME")
    rolling = _inception_estimator().fit_rolling(prices, returns, time_period=qis.TimePeriod(dates[0], dates[-1]))
    assert list(rolling.snapshots) == list(dates)
    for date, snapshot in rolling.snapshots.items():
        residual = snapshot.fit_statistics["residual_var"]
        assert np.isfinite(residual).all() and (residual > 0).all()
        if date <= pd.Timestamp("2018-06-30"):
            assert snapshot.factor_covariance.loc["New"].eq(0).all()
            assert snapshot.factor_covariance["New"].eq(0).all()
        if date < pd.Timestamp("2019-05-31"):
            assert snapshot.loadings["New"].eq(0).all()
        else:
            assert snapshot.loadings.loc["B", "New"] != 0


def test_current_variance_precedes_factor_loading(inception_panel: _InceptionPanel) -> None:
    """The second return starts centred variance and the twelfth starts the regression."""
    prices, returns = inception_panel
    estimator = _inception_estimator()
    changes = np.log(prices["New"]).diff().dropna()
    expected = changes.ewm(span=SPAN).var() * 12
    for count, (date, variance) in enumerate(expected.iloc[1:12].items(), start=2):
        snapshot = estimator.fit_current(prices, returns, cutoff=date)
        np.testing.assert_allclose(snapshot.factor_covariance.loc["New", "New"], variance, rtol=1e-10, atol=0)
        if count < 12:
            assert snapshot.loadings["New"].eq(0).all()
        else:
            assert snapshot.loadings.loc["B", "New"] != 0


@pytest.mark.parametrize("mode", [fl.LassoModelType.LASSO, fl.LassoModelType.RIDGE])
def test_inactive_factor_matches_reduced_panel(
    inception_panel: _InceptionPanel, mode: fl.LassoModelType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing New leaves each asset's other loadings and residual variance unchanged."""
    prices, returns = inception_panel
    estimator = _inception_estimator(mode)
    ridge = mode == fl.LassoModelType.RIDGE
    if not ridge:
        from functools import partialmethod
        import cvxpy as cp

        # A zero constraint and a dropped column give different solver paths to the same optimum.
        assert estimator.lasso_model.solver == "CLARABEL"
        solve = partialmethod(cp.Problem.solve, tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12)
        monkeypatch.setattr(cp.Problem, "solve", solve)
    reduced = prices.drop(columns="New")
    # Start just before activation and shorten the history back to the first quote.
    for date in prices.loc["2018-05-31":"2019-04-30"].index[::-1]:
        actual = estimator.fit_current(prices, returns, cutoff=date)
        expected = estimator.fit_current(reduced, returns, cutoff=date)
        pd.testing.assert_frame_equal(
            actual.loadings[reduced.columns], expected.loadings, rtol=0, atol=0 if ridge else 2e-5,
        )
        pd.testing.assert_series_equal(
            actual.fit_statistics["residual_var"], expected.fit_statistics["residual_var"],
            rtol=0 if ridge else 1e-6, atol=0,
        )


@pytest.mark.parametrize("demean", [True, False])
def test_ridge_intercept_only_until_first_eligible_factor(inception_panel: _InceptionPanel, demean: bool) -> None:
    """Twelve response rows give eleven factor returns. The next month restores the configured fit."""
    prices, returns = inception_panel
    estimator = _inception_estimator(fl.LassoModelType.RIDGE)
    estimator.lasso_model.demean = demean
    first, second = returns["ME"].index[11:13]
    rolling = estimator.fit_rolling(prices, returns, time_period=qis.TimePeriod(first, second))
    expected = returns["ME"].loc[:first].iloc[1:].ewm(span=SPAN).var().iloc[-1] * 12
    for fit in (rolling.snapshots[first], estimator.fit_current(prices, returns, cutoff=first)):
        assert fit.loadings.columns.equals(prices.columns)
        assert fit.loadings.eq(0).all().all()
        np.testing.assert_allclose(fit.fit_statistics["residual_var"], expected, rtol=1e-10, atol=0)
    direct = estimator.fit_current(prices, returns, cutoff=second)
    assert direct.loadings.loc["A", "Equity"] != 0
    pd.testing.assert_frame_equal(rolling.snapshots[second].loadings, direct.loadings, check_exact=True)
    assert estimator.lasso_model.demean is demean
    assert estimator.lasso_model.reg_lambda == 1e-6


def test_ridge_intercept_only_before_any_quote(inception_panel: _InceptionPanel) -> None:
    """An entirely unquoted panel still has an observable response variance."""
    prices, returns = inception_panel
    estimator = _inception_estimator(fl.LassoModelType.RIDGE)
    date = pd.Timestamp("2018-04-30")
    fit = estimator.fit_current(prices[["New"]], returns, cutoff=date)
    expected = returns["ME"].loc[:date].iloc[1:].ewm(span=SPAN).var().iloc[-1] * 12
    assert fit.loadings["New"].eq(0).all()
    np.testing.assert_allclose(fit.fit_statistics["residual_var"], expected, rtol=1e-10, atol=0)


def test_supplied_covariance_keeps_values_during_warmup(inception_panel: _InceptionPanel) -> None:
    """Even a full supplied covariance cannot activate a factor early."""
    prices, returns = inception_panel
    date = pd.Timestamp("2019-04-30")
    matrix = pd.DataFrame(0.01 * np.eye(3), index=prices.columns, columns=prices.columns)
    supplied = fm.DatedFactorCovariance(matrix, date, date)
    result = _inception_estimator().fit_current(prices, returns, cutoff=date, factor_covariance=supplied)
    pd.testing.assert_frame_equal(result.factor_covariance, matrix, check_exact=True)
    assert result.loadings["New"].eq(0).all()


def test_two_returns_suffice_without_warmup(inception_panel: _InceptionPanel) -> None:
    """With no response warm-up, current and rolling fits still require two factor returns."""
    prices, returns = inception_panel
    estimator = _inception_estimator(warmup=None)
    first, second = pd.Timestamp("2018-06-30"), pd.Timestamp("2018-07-31")
    direct = estimator.fit_current(prices, returns, cutoff=second)
    assert direct.loadings.loc["B", "New"] != 0
    rolling = estimator.fit_rolling(prices, returns, time_period=qis.TimePeriod(first, second))
    assert rolling.snapshots[first].loadings["New"].eq(0).all()
    pd.testing.assert_frame_equal(rolling.snapshots[second].loadings, direct.loadings, check_exact=True)
