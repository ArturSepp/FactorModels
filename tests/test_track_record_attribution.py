"""Opening-exposure, release-calendar and accounting contracts for fund attribution."""
from dataclasses import replace
from datetime import time

import numpy as np
import pandas as pd
import pytest
import qis

from factormodels import RollingFactorModel, snapshot_from_moments
from factormodels.analytics._track_record_inputs import MonthlyReturns, SnapshotHistory, prepare_track_record_inputs
from factormodels.estimation._track_record_attribution import attribute_track_record


def inputs(periods=84):
    dates = pd.date_range("2019-01-31", periods=periods, freq="ME", name="month")
    rng = np.random.default_rng(93)
    market, style = rng.normal(0, .025, (2, periods))
    cash = np.full(periods, .001)
    fund = cash + .002 + .8 * market - .3 * style + rng.normal(0, .001, periods)

    def series(values, definition, source):
        return MonthlyReturns(pd.Series(values, index=dates), "USD", "decimal", definition, source, dates[-1])

    # The user factor 'Total' deliberately collides with QIS's display total.
    return dict(fund=series(fund, "total_return", "fund"), cash=series(cash, "cash_return", "cash"),
                share_class="A", fee_basis="net", attribution_benchmark="Fund model",
                factors={("proxies", "M"): series(market, "excess_return", "market"),
                         ("proxies", "S"): series(style, "long_short_payoff", "style"),
                         ("extra", "X"): series(market + style, "excess_return", "extra")},
                benchmarks={"Fund model": {"Total": ("proxies", "M"), "Style": ("proxies", "S")},
                            "Other": {"Other": ("extra", "X")}})


def snapshots(events):
    models, availability = {}, {}
    labels = ["Total", "Style"]
    for cutoff, released, betas in events:
        cutoff = pd.Timestamp(cutoff)
        models[cutoff] = snapshot_from_moments(
            pd.DataFrame([betas], index=["A"], columns=labels), pd.DataFrame(np.eye(2), index=labels, columns=labels),
            pd.Series([.001], index=["A"]), date=cutoff,
            factor_return_types=dict.fromkeys(labels, qis.ReturnTypes.DIFFERENCE),
            provenance={"asset_return_type": "simple_payoff", "reference_ccy": "USD"})
        availability[cutoff] = pd.Timestamp(released)
    return SnapshotHistory(RollingFactorModel(models), availability, "supplied OLS", "archive", "60 months",
                           "USD", "excess_return")


def check_reconciliation(result, data):
    eligible = result.ledger["eligible"]
    months = result.monthly.loc[eligible]
    factors = data.benchmark_returns["Fund model"].loc[eligible]
    expected = result.opening_betas.loc[eligible] * factors
    pd.testing.assert_frame_equal(result.contributions.loc[eligible], expected)
    np.testing.assert_allclose(months["explained_excess"], expected.sum(axis=1), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(months["fund"], months["cash"] + expected.sum(axis=1) + months["unexplained_excess"],
                               rtol=1e-12, atol=1e-14)
    assert result.contributions.loc[~eligible].isna().all().all()
    assert result.monthly.loc[~eligible, ["explained_excess", "unexplained_excess"]].isna().all().all()
    assert result.covered_months == len(months)
    assert result.annualised_unexplained_mean == pytest.approx(12 * months["unexplained_excess"].mean())


def test_delay_quarterly_carry_off_grid_and_first_report_month():
    raw = inputs(7)
    raw["snapshots"] = snapshots([("2018-12-21", "2018-12-28", [1., 0.]),
                                  ("2019-03-29", "2019-04-10", [2., -.5]),
                                  ("2019-02-28", "2019-05-15", [7., 7.])])
    market = raw["factors"]["proxies", "M"]
    raw["factors"]["proxies", "M"] = replace(market, values=market.values.copy())
    raw["factors"]["proxies", "M"].values.loc["2019-04-30"] = .03
    data = prepare_track_record_inputs(**raw)
    result = attribute_track_record(data)
    np.testing.assert_allclose(result.opening_betas["Total"], [1, 1, 1, 1, 2, 2, 2])
    assert result.contributions.at[pd.Timestamp("2019-04-30"), "Total"] == pytest.approx(.03)
    may = result.ledger.loc["2019-05-31"]
    assert may["fit_cutoff"] == pd.Timestamp("2019-03-29") and may["available_at"] == pd.Timestamp("2019-04-10")
    assert may["fit_age_days"] == 32
    check_reconciliation(result, data)


def test_same_day_publication_respects_decision_clock():
    raw = inputs(5)
    raw["snapshots"] = snapshots([("2019-03-25", "2019-03-31 16:01", [3., 1.])])
    data = prepare_track_record_inputs(**raw)
    early = attribute_track_record(data, close_time=time(16))
    on_time = attribute_track_record(data, close_time=time(16, 1))
    assert early.ledger["eligible"].tolist() == [False, False, False, False, True]
    assert on_time.ledger["eligible"].tolist() == [False, False, False, True, True]


def test_missing_month_and_missing_factor_keep_the_calendar_and_opening_fit():
    raw = inputs(7)
    days = raw["fund"].values.index
    for name in ("fund", "cash"):
        raw[name] = replace(raw[name], values=raw[name].values.drop(days[2]))
    for key, history in list(raw["factors"].items()):
        gaps = [days[2], days[4]] if key == ("proxies", "S") else [days[2]]
        raw["factors"][key] = replace(history, values=history.values.drop(gaps))
    raw["snapshots"] = snapshots([("2018-12-31", "2018-12-31", [1., .5])])
    data = prepare_track_record_inputs(**raw)
    result = attribute_track_record(data)
    assert result.ledger["status"].tolist() == ["ok", "ok", "missing_realised_inputs", "ok",
                                                "missing_realised_inputs", "ok", "ok"]
    assert result.ledger["fit_cutoff"].eq(pd.Timestamp("2018-12-31")).all()
    np.testing.assert_allclose(result.opening_betas["Style"], .5)
    check_reconciliation(result, data)


@pytest.mark.parametrize("designated", [True, False])
def test_unavailable_attribution_preserves_returns_and_has_no_summary_mean(designated):
    raw = inputs(45)
    if not designated:
        raw["attribution_benchmark"] = None
    data = prepare_track_record_inputs(**raw)
    result = attribute_track_record(data, training_vintages={} if designated else None)
    reason = "no_vintage_available" if designated else "no_attribution_benchmark"
    assert result.ledger["status"].eq(reason).all()
    assert result.covered_months == 0 and np.isnan(result.annualised_unexplained_mean)
    assert result.ledger["fit_cutoff"].isna().all()
    pd.testing.assert_frame_equal(result.monthly[data.returns.columns], data.returns)


def test_trailing_ols_against_independent_calendar_fits_and_presample():
    raw = inputs()
    days = raw["fund"].values.index
    key = ("proxies", "S")
    raw["factors"][key] = replace(raw["factors"][key], values=raw["factors"][key].values.drop(days[[3, 56, 64]]))
    raw["fund"] = replace(raw["fund"], values=raw["fund"].values.drop(days[44]))
    raw["factors"]["extra", "X"] = replace(raw["factors"]["extra", "X"], values=raw["cash"].values * np.nan)
    data = prepare_track_record_inputs(**raw)
    result = attribute_track_record(data)
    assert "lagged historical reconstruction" in result.availability_convention
    assert result.ledger["comparison_included"].sum() == 0
    history = pd.concat([data.returns["fund_excess"], data.benchmark_returns["Fund model"]], axis=1)
    for i, date in enumerate(days):
        past = days[max(0, i - 60):i]
        training = history.loc[past].dropna()
        assert result.ledger.loc[date, "training_months"] == len(training)
        if len(training) < 36:
            assert result.opening_betas.loc[date].isna().all()
        else:
            x = np.column_stack((np.ones(len(training)), training.iloc[:, 1:]))
            coefficients = np.linalg.lstsq(x, training.iloc[:, 0], rcond=None)[0]
            np.testing.assert_allclose(result.opening_betas.loc[date], coefficients[1:], atol=1e-12)
    check_reconciliation(result, data)
    report_only = attribute_track_record(replace(data, training_history=None))
    pd.testing.assert_frame_equal(report_only.opening_betas, result.opening_betas)
    cropped = attribute_track_record(prepare_track_record_inputs(**raw, start=days[68]))
    pd.testing.assert_frame_equal(cropped.opening_betas, result.opening_betas.loc[days[68]:])
    pd.testing.assert_frame_equal(cropped.monthly, result.monthly.loc[days[68]:])


def test_failed_scheduled_fit_suspends_until_recovery():
    raw = inputs(14)
    dates = raw["fund"].values.index
    style = raw["factors"]["proxies", "S"]
    style_values = style.values.copy()
    style_values.iloc[5:10] = 0.
    raw["factors"]["proxies", "S"] = replace(style, values=style_values)
    data = prepare_track_record_inputs(**raw)
    result = attribute_track_record(data, window_months=5, min_months=4)
    assert result.ledger.loc[dates[9], "eligible"]
    assert result.ledger.loc[dates[10], "status"] == "rank_deficient"
    assert result.opening_betas.loc[dates[10]].isna().all()
    assert result.ledger.loc[dates[11], "eligible"]
    check_reconciliation(result, data)


def vintage(raw, release, through, adjustment=0.):
    """Prepare a coherent as-published history, including any revision in this release."""
    def dated(source):
        return replace(source, values=source.values.loc[:through].copy(), vintage=pd.Timestamp(release))
    fund = dated(raw["fund"])
    factor = dated(raw["factors"]["proxies", "M"])
    return prepare_track_record_inputs(**{
        **raw, "fund": replace(fund, values=fund.values + adjustment * factor.values), "cash": dated(raw["cash"]),
        "factors": {key: dated(source) for key, source in raw["factors"].items()},
    })


def test_ols_only_reads_released_vintage_and_ignores_later_revisions():
    raw = inputs(15)
    days = raw["fund"].values.index
    old_release, revision = days[6] + pd.Timedelta(days=8), days[9] + pd.Timedelta(days=3)
    old = vintage(raw, old_release, days[6])
    revised = vintage(raw, revision, days[9], adjustment=2.)
    data = prepare_track_record_inputs(**raw)
    archive = {old_release: old, revision: revised}
    result = attribute_track_record(data, window_months=12, min_months=4, training_vintages=archive)
    assert not result.ledger["eligible"].iloc[:8].any()
    assert result.ledger.loc[days[8], "training_months"] == 7
    assert result.ledger.loc[days[8], "last_training_month"] == days[6]
    assert result.ledger.loc[days[10], "training_vintage"] == old_release
    assert result.ledger.loc[days[11], "training_vintage"] == revision
    for i, bundle in [(8, old), (11, revised)]:
        x = bundle.benchmark_returns["Fund model"].to_numpy()
        ref = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), bundle.returns["fund_excess"], rcond=None)[0]
        np.testing.assert_allclose(result.opening_betas.iloc[i], ref[1:], atol=1e-12)
    before = attribute_track_record(data, window_months=12, min_months=4, training_vintages={old_release: old})
    for field in ("opening_betas", "contributions", "monthly", "ledger"):
        pd.testing.assert_frame_equal(getattr(result, field).iloc[:11], getattr(before, field).iloc[:11])
    with pytest.raises(ValueError, match="vintage"):
        attribute_track_record(data, training_vintages={days[8]: revised})
    check_reconciliation(result, data)


@pytest.mark.parametrize("source", ["ols", "snapshots"])
def test_future_observations_and_new_fits_cannot_change_the_past(source):
    raw = inputs()
    dates = raw["fund"].values.index
    boundary = dates[65]
    events = [("2018-12-31", "2018-12-31", [.7, .9])]
    if source == "snapshots":
        raw["snapshots"] = snapshots(events)
    before = attribute_track_record(prepare_track_record_inputs(**raw, end=boundary))
    for key, history in list(raw["factors"].items()):
        raw["factors"][key] = replace(history, values=history.values.where(dates <= boundary, .5))
    raw["fund"] = replace(raw["fund"], values=raw["fund"].values.where(dates <= boundary, .9))
    if source == "snapshots":
        raw["snapshots"] = snapshots(events + [("2022-03-15", dates[69], [2., -3.])])
    after = attribute_track_record(prepare_track_record_inputs(**raw))
    for field in ("opening_betas", "contributions", "monthly", "ledger"):
        pd.testing.assert_frame_equal(getattr(after, field).loc[:boundary], getattr(before, field))
