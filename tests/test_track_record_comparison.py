"""Independent references for common-sample monthly benchmark comparisons."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from statsmodels.regression.linear_model import OLS

from factormodels.analytics._track_record_inputs import MonthlyReturns, french_benchmarks, prepare_track_record_inputs
from factormodels.estimation._track_record_comparison import fit_track_record_benchmarks


@pytest.fixture
def histories():
    """120 months of synthetic factor exposures and serially dependent residuals."""
    dates = pd.date_range("2015-01-31", periods=120, freq="ME", name="month")
    rng = np.random.default_rng(723)
    specs = french_benchmarks()

    def history(values, definition, source):
        return MonthlyReturns(pd.Series(values, index=dates), "USD", "decimal", definition, source, dates[-1])

    factors = {}
    for columns in specs.values():
        for label, key in columns.items():
            if key not in factors:
                definition = "excess_return" if label == "Mkt-RF" else "long_short_payoff"
                factors[key] = history(rng.normal(.002, .025, len(dates)), definition, key[0])
    # Both French panels use the same market and value factors, with different SMB series.
    for label in ("Mkt-RF", "HML"):
        factors["FF5", label] = replace(factors["FF3", label], source="FF5")
    cash = history(rng.uniform(.0005, .002, len(dates)), "cash_return", "cash")
    noise = rng.normal(0, .008, len(dates) + 1)
    total = (cash.values + .002 + .83 * factors["FF3", "Mkt-RF"].values
             - .22 * factors["FF5", "SMB"].values + .43 * factors["Momentum", "Mom"].values
             + noise[1:] + .65 * noise[:-1])
    return dict(fund=history(total, "total_return", "fund"), cash=cash, share_class="Fund I", fee_basis="net",
                factors=factors, benchmarks=specs)


def check_estimates(result, name, panel, params, covariance, alpha_bounds, rsq, adj_rsq, vol, fitted):
    row = result.summary.loc[name]
    assert row["status"] == "ok"
    assert row["alpha_interval_status"] == "approximate_pointwise_normal"
    assert row["r_squared_status"] == "ok"
    assert row["alpha_annual"] == pytest.approx(12 * params[0])
    assert row["alpha_hac_se_annual"] == pytest.approx(12 * np.sqrt(covariance[0, 0]))
    np.testing.assert_allclose(row[["alpha_lower_annual", "alpha_upper_annual"]].to_numpy(float),
                               12 * alpha_bounds, atol=1e-12)
    np.testing.assert_allclose([row["r_squared"], row["adjusted_r_squared"], row["residual_volatility_annual"]],
                               [rsq, adj_rsq, vol], atol=1e-12)
    coefficients = result.coefficients.xs(name, level="benchmark")
    assert coefficients.index.tolist() == panel.columns.tolist()
    np.testing.assert_allclose(coefficients["beta"], params[1:], atol=1e-12)
    np.testing.assert_allclose(coefficients["hac_se"], np.sqrt(np.diag(covariance))[1:], atol=1e-12)
    matrix = result.hac_covariances[name]
    assert list(matrix.index) == [("intercept", ""), *(("beta", factor) for factor in panel)]
    pd.testing.assert_index_equal(matrix.index, matrix.columns)
    np.testing.assert_allclose(matrix, covariance, atol=1e-13, rtol=1e-10)
    predictions = result.fitted_excess_returns[name].dropna()
    pd.testing.assert_index_equal(predictions.index, panel.index)
    np.testing.assert_allclose(predictions, fitted, atol=1e-12)


def test_complete_calendar_against_statsmodels(histories):
    data = prepare_track_record_inputs(**histories)
    result = fit_track_record_benchmarks(data)
    assert result.summary.index.tolist() == list(histories["benchmarks"])
    assert result.alpha_confidence_level == .95
    n = len(data.returns)
    lags = int(4 * (n / 100) ** (2 / 9))
    assert result.summary["hac_lags"].eq(lags).all()
    assert result.summary["common_months"].eq(n).all()
    assert result.summary["excluded_months"].eq(0).all()
    assert result.coefficients.at[("FF3", "SMB"), "panel"] == "FF3"
    assert result.coefficients.at[("FF5", "SMB"), "panel"] == "FF5"
    for name, panel in data.benchmark_returns.items():
        design = np.column_stack((np.ones(n), panel))
        ref = OLS(data.returns["fund_excess"].to_numpy(), design).fit(
            cov_type="HAC", cov_kwds={"maxlags": lags, "kernel": "bartlett", "use_correction": True}, use_t=False)
        check_estimates(result, name, panel, ref.params, ref.cov_params(), ref.conf_int()[0], ref.rsquared,
                        ref.rsquared_adj, np.sqrt(12 * ref.mse_resid), ref.fittedvalues)


def test_missing_months_against_calendar_sandwich(histories):
    # CAPM has all its factors. Another model's late inception and internal gaps restrict CAPM too.
    dates = histories["fund"].values.index
    gaps = [*range(18), 22, 37, 38, 57, 72]
    mom = histories["factors"]["Momentum", "Mom"]
    histories["factors"]["Momentum", "Mom"] = replace(mom, values=mom.values.drop(dates[gaps]))
    data = prepare_track_record_inputs(**histories)
    result = fit_track_record_benchmarks(data, hac_lags=5)
    used = dates.delete(gaps)
    np.testing.assert_array_equal(result.sample.index[result.sample["included"]], used)
    assert result.sample.at[dates[37], "missing_inputs"] == (("Momentum", "Mom"),)
    assert result.summary["requested_months"].eq(120).all()
    assert result.summary["excluded_months"].eq(len(gaps)).all()
    assert result.summary["common_months"].eq(len(used)).all()
    assert result.summary["first_used"].eq(used[0]).all() and result.summary["last_used"].eq(used[-1]).all()
    assert result.summary["hac_lags"].eq(5).all()
    # The default is 3 for 97 usable months and 4 for 120 requested months.
    assert fit_track_record_benchmarks(data).summary["hac_lags"].eq(3).all()
    # Dense Bartlett kernel on every calendar month, with zero design scores at excluded dates.
    pos = np.arange(len(dates))
    kernel = np.maximum(1 - np.abs(pos[:, None] - pos) / 6, 0)
    y = data.returns.loc[used, "fund_excess"].to_numpy()
    for name, full_panel in data.benchmark_returns.items():
        panel = full_panel.loc[used]
        design = np.column_stack((np.ones(len(y)), panel))
        n, p = design.shape
        params = np.linalg.lstsq(design, y, rcond=None)[0]
        fitted = design @ params
        residual = y - fitted
        scores = np.zeros((len(dates), p))
        scores[dates.isin(used)] = design * residual[:, None]
        bread = np.linalg.inv(design.T @ design)
        covariance = (n / (n - p)) * bread @ scores.T @ kernel @ scores @ bread
        alpha_bounds = params[0] + norm.ppf([.025, .975]) * np.sqrt(covariance[0, 0])
        rsq = 1 - (residual @ residual) / np.sum((y - y.mean()) ** 2)
        check_estimates(result, name, panel, params, covariance, alpha_bounds, rsq,
                        1 - (1 - rsq) * (n - 1) / (n - p), np.sqrt(12 * (residual @ residual) / (n - p)), fitted)
        compressed = OLS(y, design).fit(cov_type="HAC", cov_kwds={"maxlags": 5, "use_correction": True})
        assert not np.allclose(covariance, compressed.cov_params(), rtol=1e-4, atol=1e-12)


def test_rank_deficient_benchmark_preserves_other_models(histories):
    histories["benchmarks"]["duplicate"] = {"market": ("FF3", "Mkt-RF"), "copy": ("FF3", "Mkt-RF")}
    # A caller-defined factor can itself be called 'intercept'.
    histories["benchmarks"]["custom"] = {"intercept": ("FF3", "Mkt-RF")}
    result = fit_track_record_benchmarks(prepare_track_record_inputs(**histories))
    assert result.summary.loc["duplicate", "status"] == "rank_deficient"
    assert pd.isna(result.summary.loc["duplicate", "alpha_annual"])
    assert result.coefficients.loc["duplicate", "beta"].isna().all()
    assert result.fitted_excess_returns["duplicate"].isna().all()
    assert result.hac_covariances["duplicate"].isna().all().all()
    assert result.summary.loc["CAPM", "status"] == "ok"
    assert result.summary.loc["custom", "alpha_annual"] == result.summary.loc["CAPM", "alpha_annual"]
    assert result.hac_covariances["custom"].index.is_unique


@pytest.mark.parametrize("length", [0, 35, 36])
def test_history_threshold_and_empty_intersection(histories, length):
    mom = histories["factors"]["Momentum", "Mom"]
    histories["factors"]["Momentum", "Mom"] = replace(mom, values=mom.values.iloc[:length])
    result = fit_track_record_benchmarks(prepare_track_record_inputs(**histories))
    assert result.summary["common_months"].eq(length).all()
    expected = {0: "no_common_months", 35: "insufficient_observations", 36: "ok"}
    assert result.summary["status"].eq(expected[length]).all()
    if length < 36:
        assert result.coefficients["hac_se"].isna().all()
        assert result.summary["alpha_annual"].isna().all()
    if length == 0:
        assert result.summary[["first_used", "last_used"]].isna().all().all()


def test_residual_degrees_of_freedom_are_model_specific(histories):
    data = prepare_track_record_inputs(**histories, end="2015-07-31")
    result = fit_track_record_benchmarks(data, min_months=3, hac_lags=0)
    assert result.summary.loc["FF5+Mom", "status"] == "insufficient_observations"  # N = p = 7
    assert result.summary.loc["FF5", "status"] == "ok"
    assert result.summary["common_months"].eq(7).all()


def test_constant_excess_return_preserves_point_estimate(histories):
    cash = histories["cash"].values * 0
    histories["cash"] = replace(histories["cash"], values=cash)
    histories["fund"] = replace(histories["fund"], values=cash + .003)
    result = fit_track_record_benchmarks(prepare_track_record_inputs(**histories))
    np.testing.assert_allclose(result.summary["alpha_annual"], .036)
    np.testing.assert_allclose(result.summary["residual_volatility_annual"], 0, atol=1e-15)
    assert result.summary["r_squared_status"].eq("zero_response_variance").all()
    assert result.summary["alpha_interval_status"].eq("zero_hac_standard_error").all()
    undefined = ["r_squared", "adjusted_r_squared", "alpha_lower_annual", "alpha_upper_annual"]
    assert result.summary[undefined].isna().all().all()


@pytest.mark.parametrize("kwargs", [{"hac_lags": -1}, {"hac_lags": True}, {"min_months": 2}, {"min_months": 3.5}])
def test_invalid_inference_settings(histories, kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        fit_track_record_benchmarks(prepare_track_record_inputs(**histories), **kwargs)
