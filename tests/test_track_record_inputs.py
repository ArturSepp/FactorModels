"""Stage 1 acceptance contracts for a single monthly fund track record."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import qis

from factormodels import RollingFactorModel, snapshot_from_moments
from factormodels.analytics._track_record_inputs import (
    MonthlyReturns, SnapshotHistory, french_benchmarks, prepare_track_record_inputs,
)


@pytest.fixture
def inputs():
    """Four reproducible months with independent FF3 and FF5 size factors."""
    dates = pd.date_range("2024-01-31", periods=4, freq="ME")

    def history(values, definition, source):
        return MonthlyReturns(pd.Series(values, index=dates), "USD", "decimal",
                              definition, source, pd.Timestamp("2024-05-10"))

    specs = french_benchmarks()
    factors = {}
    for spec in specs.values():
        for factor, key in spec.items():
            offset = (len(factors) + 1) * .01
            if key not in factors:
                definition = "excess_return" if factor == "Mkt-RF" else "long_short_payoff"
                factors[key] = history(offset + np.arange(4) * .001, definition, key[0])
    return dict(fund=history([.015, .025, .035, .045], "total_return", "fund books"),
                cash=history([.001, .002, .003, .004], "cash_return", "cash file"),
                share_class="Fund I", fee_basis="net", factors=factors, benchmarks=specs,
                attribution_benchmark="CAPM")


def test_calendar_gaps_have_named_reasons_and_one_common_mask(inputs):
    # March is absent from the fund, January from momentum, February from cash.
    inputs["fund"] = replace(inputs["fund"], values=inputs["fund"].values.iloc[[3, 0, 1]])
    inputs["cash"] = replace(inputs["cash"], values=inputs["cash"].values.mask([False, True, False, False]))
    key = ("Momentum", "Mom")
    inputs["factors"][key] = replace(inputs["factors"][key], values=inputs["factors"][key].values.iloc[1:])
    data = prepare_track_record_inputs(**inputs, start="2023-12-01")
    grid = pd.date_range("2023-12-31", "2024-04-30", freq="ME", name="month")
    pd.testing.assert_index_equal(data.sample.index, grid)
    assert data.sample["included"].tolist() == [False, False, False, False, True]
    assert data.sample.loc[grid[1], "missing_inputs"] == (key,)
    assert data.sample.loc[grid[2], "missing_inputs"] == ("cash",)
    assert data.sample.loc[grid[3], "missing_inputs"] == ("fund",)
    assert data.sample.loc[grid[4], "missing_inputs"] == ()
    assert data.attribution_inputs["input_complete"].tolist() == [False, True, False, False, True]
    assert data.returns.loc[grid[4], "fund_excess"] == pytest.approx(.041)
    for panel in data.benchmark_returns.values():
        pd.testing.assert_index_equal(panel.index, grid)
    assert data.benchmark_summary["common_months"].tolist() == [1] * 4


def test_published_benchmark_sources_and_funded_factor_conversion(inputs):
    key = ("custom", "Bond")
    inputs["factors"][key] = replace(inputs["fund"], unit="percent", values=inputs["fund"].values * 100)
    inputs["benchmarks"]["Multi-asset"] = {"Bond": key}
    data = prepare_track_record_inputs(**inputs)
    assert list(data.benchmark_returns) == ["CAPM", "FF3", "FF5", "FF5+Mom", "Multi-asset"]
    pd.testing.assert_series_equal(data.benchmark_returns["FF3"]["SMB"],
                                   inputs["factors"][("FF3", "SMB")].values, check_names=False,
                                   check_freq=False)
    assert not np.allclose(data.benchmark_returns["FF3"]["SMB"], data.benchmark_returns["FF5"]["SMB"])
    np.testing.assert_allclose(data.benchmark_returns["Multi-asset"]["Bond"], [.014, .023, .032, .041])
    np.testing.assert_allclose(data.benchmark_returns["CAPM"]["Mkt-RF"], inputs["factors"][("FF3", "Mkt-RF")].values)
    meta = data.factor_definitions.loc[("Multi-asset", "Bond")]
    assert (meta["panel"], meta["column"], meta["source"], meta["input_unit"]) == (*key, "fund books", "percent")
    assert meta["vintage"] == pd.Timestamp("2024-05-10")
    assert (data.share_class, data.currency, data.fee_basis) == ("Fund I", "USD", "net")


@pytest.mark.parametrize(("which", "change", "message"), [
    ("fund", {"definition": "log_return"}, "definition"),
    ("cash", {"definition": "annual_yield"}, "definition"),
    ("factor", {"unit": "basis_points"}, "unit"),
    ("factor", {"definition": "price_level"}, "definition"),
    ("factor", {"currency": "EUR"}, "currency"),
    ("cash", {"currency": "CHF"}, "currency"),
    ("fund", {"vintage": "not a date"}, "vintage"),
    ("factor", {"vintage": "2024-03-31"}, "vintage"),
])
def test_incompatible_returns_and_metadata(inputs, which, change, message):
    owner, key = (inputs["factors"], ("FF3", "SMB")) if which == "factor" else (inputs, which)
    owner[key] = replace(owner[key], **change)
    with pytest.raises(ValueError, match=message):
        prepare_track_record_inputs(**inputs)


@pytest.mark.parametrize("which", ["fund", "cash", "factor"])
def test_two_observations_in_one_month_are_rejected(inputs, which):
    owner, key = (inputs["factors"], ("FF5", "SMB")) if which == "factor" else (inputs, which)
    values = owner[key].values.copy()
    values.index = pd.to_datetime(["2024-01-15", "2024-01-31", "2024-03-31", "2024-04-30"])
    owner[key] = replace(owner[key], values=values)
    with pytest.raises(ValueError, match="duplicate month"):
        prepare_track_record_inputs(**inputs)


def test_missing_benchmark_sources_and_accidental_ff3_substitution(inputs):
    del inputs["factors"][("FF3", "SMB")]
    with pytest.raises(ValueError, match="SMB"):
        prepare_track_record_inputs(**inputs)
    inputs["benchmarks"]["FF3"]["SMB"] = ("FF5", "SMB")
    with pytest.raises(ValueError, match="FF3"):
        prepare_track_record_inputs(**inputs)
    assert french_benchmarks()["FF3"]["SMB"] == ("FF3", "SMB")


def test_no_common_months_preserves_the_requested_window(inputs):
    result = prepare_track_record_inputs(**inputs, start="2023-10-01", end="2023-12-31")
    assert len(result.sample) == 3
    assert not result.sample["included"].any()
    assert result.benchmark_summary["status"].eq("no_common_months").all()


def test_internal_month_absent_from_every_source_is_retained(inputs):
    def gap(history):
        values = history.values.iloc[[0, 2, 3]].copy()
        values.index = values.index.to_period("M")
        return replace(history, values=values)

    inputs["fund"], inputs["cash"] = gap(inputs["fund"]), gap(inputs["cash"])
    inputs["factors"] = {key: gap(history) for key, history in inputs["factors"].items()}
    data = prepare_track_record_inputs(**inputs)
    feb = pd.Timestamp("2024-02-29")
    assert data.sample["included"].tolist() == [True, False, True, True]
    assert set(data.sample.at[feb, "missing_inputs"]) == {"fund", "cash", *inputs["factors"]}
    assert data.returns.loc[feb].isna().all()
    assert all(panel.loc[feb].isna().all() for panel in data.benchmark_returns.values())


def test_cash_is_subtracted_once_after_mixed_unit_conversion(inputs):
    raw_cash = inputs["cash"].values * 100
    inputs["cash"] = replace(inputs["cash"], unit="percent", values=raw_cash)
    inputs["attribution_benchmark"] = None
    data = prepare_track_record_inputs(**inputs)
    np.testing.assert_allclose(data.returns["fund_excess"], [.014, .023, .032, .041])
    np.testing.assert_allclose(raw_cash, [.1, .2, .3, .4])
    assert data.return_definitions.at["cash", "input_unit"] == "percent"
    assert data.snapshots is None and data.attribution_inputs.empty
    assert data.sample["included"].all()


def test_point_changes_cannot_be_used_as_funded_factor_returns(inputs):
    key = ("custom", "Yield")
    inputs["factors"][key] = replace(inputs["cash"], definition="yield_change")
    inputs["benchmarks"]["Rates"] = {"Yield": key}
    with pytest.raises(ValueError, match="definition"):
        prepare_track_record_inputs(**inputs)


def test_snapshot_availability_and_coordinates(inputs):
    cutoff = pd.Timestamp("2024-03-31")
    betas = pd.DataFrame([[1.]], index=["Fund I"], columns=["Mkt-RF"])

    def rolling(coordinate):
        model = snapshot_from_moments(
            betas, pd.DataFrame([[.01]], index=betas.columns, columns=betas.columns),
            pd.Series([.001], index=betas.index), date=cutoff,
            factor_return_types={"Mkt-RF": coordinate},
            provenance={"asset_return_type": "simple_payoff", "reference_ccy": "USD"})
        return RollingFactorModel({cutoff: model})

    history = SnapshotHistory(rolling(qis.ReturnTypes.DIFFERENCE), {cutoff: pd.Timestamp("2024-04-10")},
                              estimator="OLS", source="dated model archive", fit_window="60 months",
                              currency="USD", response_definition="excess_return")
    result = prepare_track_record_inputs(**inputs, snapshots=history)
    assert result.snapshots.available_at[cutoff] == pd.Timestamp("2024-04-10")
    assert result.attribution_benchmark == "CAPM"
    for invalid, message in [
        (replace(history, available_at={}), "cutoff"),
        (replace(history, available_at={cutoff: cutoff - pd.Timedelta(days=1)}), "availability"),
        (replace(history, model=rolling(qis.ReturnTypes.LOG)), "coordinate"),
        (replace(history, response_definition="total_return"), "excess_return"),
    ]:
        with pytest.raises(ValueError, match=message):
            prepare_track_record_inputs(**inputs, snapshots=invalid)
