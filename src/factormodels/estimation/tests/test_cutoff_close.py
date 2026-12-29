"""Check factor covariance at calendar cutoffs without a matching quote.

Purpose: Compare current and rolling estimates with independently sampled closes.
Inputs: Seeded business-day prices for three factors and quarterly fund returns.
Outputs: Assertions on covariance, loadings and the recorded observation date.
Units: Annual log-return covariance, dimensionless loadings and calendar days.
Conditioning: The last available factor close precedes a Saturday month end.
Ownership: FactorModels owns cutoff handling, pandas supplies the reference grid.
"""

import numpy as np
import pandas as pd
import pytest
import qis
from factorlasso import LassoModel

from factormodels import FactorCovarEstimator


CUTOFF = pd.Timestamp("2022-12-31")
PREVIOUS = pd.Timestamp("2022-11-30")


@pytest.fixture
def panel():
    """Generate business-day closes through Friday and returns on the quarterly grid."""
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2012-01-02", "2022-12-30")
    steps = rng.normal(0.0002, 0.01, (len(days), 3))
    prices = pd.DataFrame(100 * np.exp(steps.cumsum(axis=0)), index=days, columns=["Equity", "Rates", "Credit"])
    quarterly = np.log(prices.resample("QE").last()).diff().dropna()
    fund = quarterly.to_numpy() @ np.array([0.8, 0.1, 0.4]) + rng.normal(0, 0.02, len(quarterly))
    return prices, {"QE": pd.DataFrame({"Fund": fund}, index=quarterly.index)}


def _monthly():
    """Use a three-year covariance span with quarterly asset observations."""
    return FactorCovarEstimator(lasso_model=LassoModel(span=12), factor_returns_freq="ME", factor_covar_span=36)


def _assert_covariance(actual, expected):
    """Compare every entry and both factor axes, without an absolute tolerance."""
    pd.testing.assert_frame_equal(actual.factor_covariance, expected.factor_covariance, rtol=1e-12, atol=0.0)


def test_current_includes_saturday_month_end(panel):
    """The December close changes the November estimate."""
    prices, returns = panel
    estimator = _monthly()
    current = estimator.fit_current(prices, returns, cutoff=CUTOFF)
    reference = estimator.fit_current(prices.resample("ME").last(), returns, cutoff=CUTOFF)
    previous = estimator.fit_current(prices, returns, cutoff=PREVIOUS)
    assert current.provenance["factor_observation_date"] == pd.Timestamp("2022-12-30")
    _assert_covariance(current, reference)
    assert not np.allclose(current.factor_covariance, previous.factor_covariance, rtol=1e-12, atol=0.0)


def test_rolling_keeps_friday_observation_at_saturday_month_end(panel):
    """A scheduled calendar cutoff includes December and records Friday as the last quote."""
    prices, returns = panel
    estimator = _monthly()
    rolling = estimator.fit_rolling(prices, returns, time_period=qis.TimePeriod("2022-10-01", CUTOFF))
    snapshot = rolling.snapshots[CUTOFF]
    assert snapshot.provenance["factor_observation_date"] == pd.Timestamp("2022-12-30")
    reference = estimator.fit_current(prices.resample("ME").last(), returns, cutoff=CUTOFF)
    _assert_covariance(snapshot, reference)


@pytest.mark.parametrize("age_days", [4, 5])
def test_last_close_age_in_calendar_days(panel, age_days):
    """Use Tuesday's close at the Saturday cutoff, but leave Monday's history unextended."""
    prices, returns = panel
    last_close = CUTOFF - pd.Timedelta(days=age_days)
    history = prices.loc[:last_close]
    estimator = _monthly()
    current = estimator.fit_current(history, returns, cutoff=CUTOFF)
    assert current.provenance["factor_observation_date"] == last_close
    reference_date = CUTOFF if age_days == 4 else PREVIOUS
    reference = estimator.fit_current(history.resample("ME").last(), returns, cutoff=reference_date)
    _assert_covariance(current, reference)


def test_weekly_sampling_unchanged_on_saturday(panel):
    """The default Wednesday grid already includes the last full week."""
    prices, returns = panel
    carried = prices.copy()
    carried.loc[CUTOFF] = prices.iloc[-1]
    estimator = FactorCovarEstimator(lasso_model=LassoModel(span=12))
    current = estimator.fit_current(prices, returns, cutoff=CUTOFF)
    _assert_covariance(current, estimator.fit_current(carried, returns, cutoff=CUTOFF))


def test_loadings_use_last_observed_close(panel):
    """Quarterly regression already aligns Friday's close to Saturday's asset date."""
    prices, returns = panel
    carried = prices.copy()
    carried.loc[CUTOFF] = prices.iloc[-1]
    estimator = _monthly()
    current = estimator.fit_current(prices, returns, cutoff=CUTOFF)
    reference = estimator.fit_current(carried, returns, cutoff=CUTOFF)
    pd.testing.assert_frame_equal(current.loadings, reference.loadings, rtol=1e-12, atol=1e-14)
