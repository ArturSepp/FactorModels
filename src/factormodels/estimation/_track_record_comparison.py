"""Fit monthly fund benchmark regressions on identical calendar months.

Purpose: Measure the sensitivity of a fund's historical regression intercept to the benchmark.
Inputs: Prepared monthly excess fund returns, benchmark panels and one common inclusion ledger.
Outputs: Model diagnostics, pointwise alpha intervals, beta estimates and full HAC covariance matrices.
Units: Betas are dimensionless. Alpha and its uncertainty scale by 12, residual volatility by sqrt(12).
Conditioning: Equal-weight OLS with intercept on the included months, Bartlett HAC on the original calendar.
Ownership: FactorLasso supplies regression and interval inference, QIS scores the fit, FM labels the comparison.
"""
from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd
import qis
from factorlasso import compute_wls_hac_statistics, linear_confidence_intervals

from factormodels.analytics._track_record_inputs import PreparedTrackRecord
from factormodels.analytics._track_record_results import TrackRecordComparison

__all__ = ["fit_track_record_benchmarks"]


def _integer(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return int(value)


def fit_track_record_benchmarks(
    data: PreparedTrackRecord, *, hac_lags: int | None = None, min_months: int = 36,
) -> TrackRecordComparison:
    """Fit all prepared benchmarks with one sample and one calendar-month bandwidth.

    Args:
        data: Result of prepare_track_record_inputs. Every panel uses its monthly calendar.
        hac_lags: Nonnegative Bartlett bandwidth in months. Defaults to floor(4*(N/100)^(2/9))
            using the common count N. A missing month retains its place in lag products.
        min_months: Minimum common observations. FL also requires N > number of parameters.

    Returns:
        Historical arithmetic alpha and its pointwise approximate 95% normal interval,
        centred and adjusted R-squared, annual residual volatility, and labelled HAC
        evidence. FL's coefficient covariance includes the N/(N-p) correction.
    """
    min_months = _integer(min_months, "min_months", 3)
    included = data.sample["included"]
    grid = included.index
    response = data.returns["fund_excess"]
    if not response.index.equals(grid):
        raise ValueError("fund response and sample must share the same monthly calendar")
    observed = response.loc[included]
    n = len(observed)
    lags = int(4 * (n / 100) ** (2 / 9)) if hac_lags is None else _integer(hac_lags, "hac_lags", 0)
    weights = included.to_numpy(dtype=float)
    confidence = .95
    summary_rows = []
    coefficients = {}
    covariances = {}
    fitted = pd.DataFrame(index=grid, columns=list(data.benchmark_returns), dtype=float)

    for name, panel in data.benchmark_returns.items():
        if not panel.index.equals(grid):
            raise ValueError(f"{name}: factor panel and sample must share the same monthly calendar")
        fit = compute_wls_hac_statistics(panel, response, weights=weights, hac_lags=lags,
                                         min_periods=min_months, fit_intercept=True, return_covariance=True)
        if fit.observations != n:
            raise ValueError(f"{name}: nonfinite values on months marked as included")

        terms = pd.MultiIndex.from_tuples([("intercept", ""), *(("beta", label) for label in panel)],
                                          names=["term", "factor"])
        covariances[name] = pd.DataFrame(fit.covariance, index=terms, columns=terms)
        coefficients[name] = pd.DataFrame({"beta": fit.coefficients[1:], "hac_se": fit.standard_error[1:]},
                                          index=panel.columns)
        status = fit.status if n else "no_common_months"
        row = dict(benchmark=name, requested_months=len(grid), common_months=n, excluded_months=len(grid) - n,
                   first_used=observed.index.min(), last_used=observed.index.max(), hac_lags=lags,
                   parameters=len(terms), status=status, r_squared_status=status, alpha_interval_status=status,
                   alpha_annual=12 * fit.coefficients[0], alpha_hac_se_annual=12 * fit.standard_error[0],
                   alpha_lower_annual=np.nan, alpha_upper_annual=np.nan, r_squared=np.nan,
                   adjusted_r_squared=np.nan, residual_volatility_annual=np.nan)
        if status == "ok":
            prediction = fit.coefficients[0] + (panel.loc[included] @ fit.coefficients[1:])
            fitted.loc[included, name] = prediction
            residual = observed - prediction
            degrees = n - len(terms)
            row["residual_volatility_annual"] = np.sqrt(12 * (residual @ residual) / degrees)
            if observed.min() == observed.max():
                row["r_squared_status"] = "zero_response_variance"
            else:
                r_squared = qis.prediction_r_squared(observed, prediction)
                row.update(r_squared=r_squared, adjusted_r_squared=1 - (1 - r_squared) * (n - 1) / degrees)

            alpha_var = fit.covariance[:1, :1]
            if not np.isfinite(alpha_var[0, 0]) or alpha_var[0, 0] < 0:
                row.update(alpha_interval_status="undefined_hac_variance", alpha_hac_se_annual=np.nan)
            elif alpha_var[0, 0] == 0:
                row["alpha_interval_status"] = "zero_hac_standard_error"
            else:
                interval = linear_confidence_intervals(fit.coefficients[:1], alpha_var, confidence=confidence)
                row.update(alpha_lower_annual=12 * interval["lower"][0],
                           alpha_upper_annual=12 * interval["upper"][0],
                           alpha_interval_status="approximate_pointwise_normal")
        summary_rows.append(row)

    estimates = pd.concat(coefficients, names=["benchmark", "factor"])
    return TrackRecordComparison(
        share_class=data.share_class, currency=data.currency, fee_basis=data.fee_basis, min_months=min_months,
        alpha_confidence_level=confidence, summary=pd.DataFrame(summary_rows).set_index("benchmark"),
        coefficients=estimates.join(data.factor_definitions, sort=False, validate="one_to_one"),
        hac_covariances=covariances, fitted_excess_returns=fitted, sample=data.sample.copy(),
        return_definitions=data.return_definitions.copy(),
    )
