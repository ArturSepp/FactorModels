"""Monthly fund track-record input contracts.

Purpose: Prepare comparable benchmark panels and retain the evidence for excluded months.
Inputs: One share class, cash, dated arithmetic returns and ordered benchmark definitions.
Outputs: Monthly decimal returns, model inventory, source tables and inclusion ledgers.
Units: One-month simple returns or long-short payoffs per unit of opening notional.
Conditioning: A shared fit mask preserves calendar gaps. Attribution has its own input mask.
Ownership: FM prepares supplied histories and coordinates. Fitting and reporting are later stages.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime

import numpy as np
import pandas as pd
from qis import ReturnTypes

from factormodels.analytics.models import RollingFactorModel

__all__ = [
    "MonthlyReturns", "SnapshotHistory", "PreparedTrackRecord", "french_benchmarks", "prepare_track_record_inputs",
]

FactorColumn = tuple[str, str]
DateInput = date | str


@dataclass(frozen=True, eq=False)
class MonthlyReturns:
    """One named input history with its original scale, economic definition and data vintage.

    Supply one observation per month on a DatetimeIndex or monthly PeriodIndex.
    Units are 'decimal' or 'percent'. Definitions are 'total_return', 'cash_return',
    'excess_return' or 'long_short_payoff'. The vintage dates the supplied file.

    Args:
        values: Numeric returns with one observation per calendar month.
        currency: Reporting currency shared with the fund and cash series.
        unit: Input scale, either decimal or percent.
        definition: Economic return definition for this series.
        source: Name of the file, provider or constructed history.
        vintage: Timezone-naive ISO date or timestamp for this version of the history.
    """

    values: pd.Series
    currency: str
    unit: str
    definition: str
    source: str
    vintage: DateInput


@dataclass(frozen=True, eq=False)
class SnapshotHistory:
    """Optional fitted history with its fund response convention and actual release dates.

    Args:
        model: Rolling arithmetic-payoff snapshots keyed by their fit cutoffs.
        available_at: Map from each cutoff to the timestamp its loadings became available.
        estimator: Name of the estimator used to produce the snapshots.
        source: Source of the supplied fits.
        fit_window: Description of the estimation window.
        currency: Currency of the fitted fund response.
        response_definition: Supply 'excess_return' for the arithmetic fund excess response.
    """

    model: RollingFactorModel
    available_at: Mapping[pd.Timestamp, DateInput]
    estimator: str
    source: str
    fit_window: str
    currency: str
    response_definition: str


@dataclass(frozen=True, eq=False)
class PreparedTrackRecord:
    """Prepared data on the requested month-end calendar.

    The sample ledger lists original missing inputs as 'fund', 'cash' or
    (panel, column). Benchmark panels retain observations outside the common mask
    for subsequent trailing fits. Attribution inputs carry only the designated
    model's availability mask. Snapshot publication dates are independent of it.
    Training history also retains supplied fund observations before the report
    start, with arithmetic response and factor columns under separate headings.

    Args:
        share_class: Fund identifier.
        currency: Common reporting currency.
        fee_basis: Gross, net or undisclosed.
        returns: Monthly fund, cash and fund excess returns in decimals.
        return_definitions: Fund and cash definitions, units, sources and vintages.
        benchmark_returns: Ordered model names and their monthly factor panels.
        benchmark_summary: Common-sample count and preparation status by benchmark.
        factor_definitions: Factor source columns, definitions, currencies, units and vintages.
        sample: Common inclusion flag and missing inputs by calendar month.
        attribution_benchmark: Designated model for attribution, if supplied.
        attribution_inputs: Realised input completeness for the designated model.
        snapshots: Validated supplied model and release history, if present.
        training_history: Designated-model training rows, including supplied pre-window history.
    """

    share_class: str
    currency: str
    fee_basis: str
    returns: pd.DataFrame
    return_definitions: pd.DataFrame
    benchmark_returns: dict[str, pd.DataFrame]
    benchmark_summary: pd.DataFrame
    factor_definitions: pd.DataFrame
    sample: pd.DataFrame
    attribution_benchmark: str | None
    attribution_inputs: pd.DataFrame
    snapshots: SnapshotHistory | None
    training_history: pd.DataFrame | None = None


def french_benchmarks() -> dict[str, dict[str, FactorColumn]]:
    """Return fresh US benchmark definitions keyed by source panel and column.

    FF3 uses the published three-factor file's size spread. FF5 and FF5+Mom
    use the five-factor file's size spread. CAPM uses the FF3 file's market.
    """
    ff3 = {name: ("FF3", name) for name in ("Mkt-RF", "SMB", "HML")}
    ff5 = {name: ("FF5", name) for name in ("Mkt-RF", "SMB", "HML", "RMW", "CMA")}
    return {"CAPM": {"Mkt-RF": ff3["Mkt-RF"]}, "FF3": ff3, "FF5": ff5,
            "FF5+Mom": {**ff5, "Mom": ("Momentum", "Mom")}}


def _label(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonblank string")
    return value


def _date(value: DateInput, field: str) -> pd.Timestamp:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{field} must be an ISO date or timestamp") from exc
    if not isinstance(value, date) or pd.isna(value):
        raise ValueError(f"{field} requires a valid date")
    stamp = pd.Timestamp(value)
    if stamp.tz is not None:
        raise ValueError(f"{field} requires a timezone-naive date")
    return stamp


def _monthly(history: MonthlyReturns, currency: str, definitions: tuple[str, ...]) -> tuple[pd.Series, dict]:
    """Validate one source in its own calendar before aligning or converting it."""
    _label(history.source, "source")
    if history.currency != currency:
        raise ValueError(f"{history.source}: currency must match {currency}")
    if history.definition not in definitions:
        raise ValueError(f"{history.source}: incompatible return definition {history.definition!r}, "
                         f"expected {definitions}")
    if history.unit not in ("decimal", "percent"):
        raise ValueError(f"{history.source}: arithmetic return unit must be decimal or percent")
    vintage = _date(history.vintage, "vintage")
    values = history.values
    if not isinstance(values, pd.Series) or values.dtype.kind not in "fiu":
        raise ValueError(f"{history.source}: expected a Series of real numeric returns")
    index = values.index
    if isinstance(index, pd.PeriodIndex) and index.freqstr == "M":
        dates = index.to_timestamp(how="end").normalize()
    elif isinstance(index, pd.DatetimeIndex) and index.tz is None:
        dates = index
    else:
        raise ValueError(f"{history.source}: expected dated monthly observations")
    months = dates.to_period("M")
    if months.hasnans or months.has_duplicates:
        raise ValueError(f"{history.source}: missing date or duplicate month")
    numbers = values.to_numpy(dtype=float, na_value=np.nan, copy=True)
    if np.isinf(numbers).any():
        raise ValueError(f"{history.source}: returns contain infinity")
    if (dates[np.isfinite(numbers)] > vintage).any():
        raise ValueError(f"{history.source}: vintage predates an observed return")
    if history.unit == "percent":
        numbers /= 100.
    metadata = dict(currency=currency, definition=history.definition, source=history.source,
                    vintage=vintage, input_unit=history.unit)
    return pd.Series(numbers, index=months.to_timestamp(how="end").normalize()).sort_index(), metadata


def _snapshot_history(history: SnapshotHistory, share_class: str, currency: str,
                      factors: pd.Index) -> SnapshotHistory:
    """Check supplied fits and retain publication times without selecting a loading."""
    for field in ("source", "estimator", "fit_window"):
        _label(getattr(history, field), field)
    if history.currency != currency or history.response_definition != "excess_return":
        raise ValueError("snapshots require the fund currency and an arithmetic excess_return response")
    fits = history.model.snapshots
    dates = {_date(key, "cutoff"): _date(value, "availability") for key, value in history.available_at.items()}
    if len(dates) != len(history.available_at) or set(fits) != set(dates):
        raise ValueError("each snapshot cutoff requires exactly one availability date")
    for cutoff, snapshot in fits.items():
        if dates[cutoff] < cutoff:
            raise ValueError("snapshot availability precedes its fit cutoff")
        loadings = snapshot.loadings
        if share_class not in loadings.index or not loadings.columns.equals(factors):
            raise ValueError("snapshot share class and ordered factors must match the attribution benchmark")
        provenance = snapshot.provenance
        if provenance.get("reference_ccy", currency) != currency:
            raise ValueError("incompatible snapshot currency")
        if (provenance.get("asset_return_type") != "simple_payoff" or
                any(t != ReturnTypes.DIFFERENCE for t in snapshot.factor_return_types.values())):
            raise ValueError("snapshot requires arithmetic payoff coordinates")
    return replace(history, available_at=dates)


def prepare_track_record_inputs(
    *, fund: MonthlyReturns, cash: MonthlyReturns, share_class: str, fee_basis: str,
    factors: Mapping[FactorColumn, MonthlyReturns], benchmarks: Mapping[str, Mapping[str, FactorColumn]],
    attribution_benchmark: str | None = None, snapshots: SnapshotHistory | None = None,
    start: DateInput | None = None, end: DateInput | None = None,
) -> PreparedTrackRecord:
    """Prepare a single-fund report on a complete monthly calendar without estimating a model.

    Args:
        fund: Simple monthly fund total returns.
        cash: Same-currency, one-month cash returns.
        share_class: Fund identifier, also the asset row in supplied snapshots.
        fee_basis: One of gross, net and undisclosed.
        factors: Source histories keyed by (panel, original column). A funded
            total-return factor uses this report's cash to form its excess return.
        benchmarks: Ordered model names mapping display factors to source columns.
            Built-in names retain the exact published source selections.
        attribution_benchmark: Optional model designated before comparing returns.
        snapshots: Optional fitted loadings with cutoff-to-publication dates.
        start: First requested month, inclusive. Defaults to the first fund month.
        end: Last requested month, inclusive. Defaults to the last fund month.

    Returns:
        Prepared inputs, provenance, exclusion ledger and model-level coverage.
    """
    _label(share_class, "share_class")
    currency = _label(fund.currency, "fund currency")
    if fee_basis not in ("gross", "net", "undisclosed"):
        raise ValueError("fee_basis must be gross, net or undisclosed")
    if not benchmarks:
        raise ValueError("at least one benchmark is required")
    if attribution_benchmark is not None and attribution_benchmark not in benchmarks:
        raise ValueError("unknown attribution benchmark")
    if snapshots is not None and attribution_benchmark is None:
        raise ValueError("supplied snapshots require an attribution benchmark")

    total, fund_meta = _monthly(fund, currency, ("total_return",))
    risk_free, cash_meta = _monthly(cash, currency, ("cash_return",))
    if total.empty and (start is None or end is None):
        raise ValueError("an empty fund history requires explicit start and end")
    first = (_date(start, "start") if start is not None else total.index[0]).to_period("M")
    last = (_date(end, "end") if end is not None else total.index[-1]).to_period("M")
    if first > last:
        raise ValueError("start month must precede or equal end month")
    grid = pd.period_range(first, last, freq="M").to_timestamp(how="end").normalize().rename("month")
    returns = pd.DataFrame({"fund": total, "cash": risk_free}, index=grid)
    returns["fund_excess"] = returns["fund"] - returns["cash"]
    return_definitions = pd.DataFrame.from_dict({"fund": fund_meta, "cash": cash_meta}, orient="index")

    standard = french_benchmarks()
    panels = {}
    source_data = {}
    training_history = None
    definitions = []
    missing = {"fund": returns["fund"].isna(), "cash": returns["cash"].isna()}
    for model, columns in benchmarks.items():
        _label(model, "benchmark")
        if not columns:
            raise ValueError(f"{model}: empty benchmark")
        if model in standard and list(columns.items()) != list(standard[model].items()):
            raise ValueError(f"{model}: built-in benchmark requires its canonical source columns and order")
        series = {}
        for label, key in columns.items():
            _label(label, "factor")
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError(f"{model}/{label}: expected a (panel, column) pair")
            for part in key:
                _label(part, "source column")
            if key not in factors:
                raise ValueError(f"{model}/{label}: missing factor source {key}")
            if key not in source_data:
                values, meta = _monthly(factors[key], currency, ("excess_return", "long_short_payoff", "total_return"))
                missing[key] = values.reindex(grid).isna()
                if meta["definition"] == "total_return":
                    values = values - risk_free
                source_data[key] = values, meta
            series[label], meta = source_data[key]
            if model in standard:
                expected = "excess_return" if label == "Mkt-RF" else "long_short_payoff"
                if meta["definition"] != expected:
                    raise ValueError(f"{model}/{label}: expected return definition {expected}")
            definitions.append(dict(benchmark=model, factor=label, panel=key[0], column=key[1], **meta))
        panels[model] = pd.DataFrame(series, index=grid)
        if model == attribution_benchmark:
            # Window boundaries for fitting are calendar dates. A missing fund
            # month contributes no training row even if factor data exists.
            training_dates = total.loc[:grid[-1]].index
            training_history = pd.concat({
                "response": (total - risk_free).reindex(training_dates).rename("fund_excess").to_frame(),
                "factor": pd.DataFrame(series, index=training_dates),
            }, axis=1)

    absent = pd.DataFrame(missing, index=grid)
    reasons = [tuple(key for key, flag in zip(missing, row) if flag) for row in absent.to_numpy()]
    sample = pd.DataFrame({"included": ~absent.any(axis=1), "missing_inputs": reasons}, index=grid)
    common = int(sample["included"].sum())
    summary = pd.DataFrame({"common_months": common, "status": "prepared" if common else "no_common_months"},
                           index=pd.Index(panels, name="benchmark"))
    attribution = pd.DataFrame(index=grid)
    if attribution_benchmark is not None:
        panel = panels[attribution_benchmark]
        attribution["input_complete"] = returns["fund_excess"].notna() & panel.notna().all(axis=1)
        if snapshots is not None:
            snapshots = _snapshot_history(snapshots, share_class, currency, panel.columns)
    return PreparedTrackRecord(
        share_class=share_class, currency=currency, fee_basis=fee_basis, returns=returns,
        return_definitions=return_definitions, benchmark_returns=panels, benchmark_summary=summary,
        factor_definitions=pd.DataFrame(definitions).set_index(["benchmark", "factor"]), sample=sample,
        attribution_benchmark=attribution_benchmark, attribution_inputs=attribution, snapshots=snapshots,
        training_history=training_history,
    )
