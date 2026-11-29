"""Monthly fund attribution with opening-known exposures.

Purpose: Trace realised excess returns to factors using the last eligible fit at each opening.
Inputs: Prepared arithmetic fund and factor histories, optional dated releases or supplied snapshots.
Outputs: Opening loadings, monthly factor contributions, unexplained returns and a dated eligibility ledger.
Units: Contributions are monthly arithmetic decimals. The annual unexplained mean scales by twelve.
Conditioning: Each decision uses only observations and releases through the previous month-end decision time.
Ownership: FL fits unpenalised trailing slopes, QIS applies lagged exposures, FM selects and audits the inputs.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import time

import numpy as np
import pandas as pd
import qis
from factorlasso import compute_wls_hac_statistics

from factormodels.analytics._track_record_inputs import DateInput, PreparedTrackRecord, SnapshotHistory, _date
from factormodels.analytics._track_record_results import TrackRecordAttribution
from factormodels.estimation._track_record_comparison import _integer

__all__ = ["attribute_track_record"]


def _training_history(data: PreparedTrackRecord) -> pd.DataFrame:
    """Use the report calendar when a prepared input has no separate pre-window history."""
    if data.training_history is not None:
        return data.training_history
    return pd.concat({"response": data.returns[["fund_excess"]],
                      "factor": data.benchmark_returns[data.attribution_benchmark]}, axis=1)


def _training_releases(
    data: PreparedTrackRecord, vintages: Mapping[DateInput, PreparedTrackRecord],
) -> dict[pd.Timestamp, pd.DataFrame]:
    """Validate coherent as-published bundles using only the designated benchmark."""
    name = data.attribution_benchmark
    fields = ["panel", "column", "definition", "currency"]
    expected = data.factor_definitions.loc[name, fields]
    releases = {}
    for date, vintage in vintages.items():
        released = _date(date, "vintage publication")
        if released in releases:
            raise ValueError("duplicate vintage publication timestamp")
        if (vintage.share_class, vintage.fee_basis, vintage.currency, vintage.attribution_benchmark) != (
                data.share_class, data.fee_basis, data.currency, name):
            raise ValueError("training vintage requires the same fund, fee basis, currency and designated benchmark")
        factors = vintage.factor_definitions.loc[name]
        if not factors[fields].equals(expected):
            raise ValueError("training vintage factor definitions or order differ from the designated benchmark")
        if max(factors["vintage"].max(), vintage.return_definitions["vintage"].max()) > released:
            raise ValueError("training vintage contains an input published after its declared release")
        releases[released] = _training_history(vintage)
    return releases


def _trailing_openings(
    data: PreparedTrackRecord, columns: pd.Index, ledger: pd.DataFrame, window_months: int, min_months: int,
    vintages: Mapping[DateInput, PreparedTrackRecord] | None,
) -> pd.DataFrame:
    """Fit at each opening decision using only its own trailing calendar window."""
    window_months = _integer(window_months, "window_months", 3)
    min_months = _integer(min_months, "min_months", 3)
    if min_months > window_months:
        raise ValueError("min_months must not exceed window_months")
    releases = _training_releases(data, vintages) if vintages is not None else {}
    if vintages is None:
        history = _training_history(data)
    published = pd.DatetimeIndex(sorted(releases))
    betas = pd.DataFrame(np.nan, index=ledger.index, columns=columns)
    for month, decision in ledger["opening_at"].items():
        if vintages is not None:
            position = published.searchsorted(decision, side="right") - 1
            if position < 0:
                ledger.at[month, "fit_status"] = "no_vintage_available"
                continue
            release = published[position]
            history = releases[release]
            ledger.at[month, "training_vintage"] = release
        cutoff = decision.normalize()
        start = cutoff - pd.offsets.MonthEnd(window_months - 1)
        sample = history.loc[start:cutoff]
        ledger.loc[month, ["fit_cutoff", "available_at"]] = [cutoff, decision]
        if sample.empty:
            ledger.at[month, "fit_status"] = "insufficient_observations"
            ledger.at[month, "training_months"] = 0
            continue
        fit = compute_wls_hac_statistics(sample["factor"], sample[("response", "fund_excess")],
                                         fit_intercept=True, min_periods=min_months)
        ledger.at[month, "training_months"] = fit.observations
        ledger.at[month, "last_training_month"] = sample.dropna().index.max()
        ledger.at[month, "fit_status"] = fit.status
        if fit.status == "ok":
            betas.loc[month] = fit.coefficients[1:]
    return betas


def _snapshot_openings(
    history: SnapshotHistory, share_class: str, columns: pd.Index, ledger: pd.DataFrame,
) -> pd.DataFrame:
    """Select by release time, retaining the greatest released cutoff if an older fit arrives late."""
    fits = history.model.snapshots
    release_dates = pd.DatetimeIndex([history.available_at[cutoff] for cutoff in fits])
    released = pd.Series(pd.DatetimeIndex(fits), index=release_dates).groupby(level=0).max().sort_index().cummax()
    selected = released.reindex(pd.DatetimeIndex(ledger["opening_at"]), method="ffill").set_axis(ledger.index)
    ledger["fit_cutoff"] = selected
    ledger["available_at"] = selected.map(history.available_at)
    by_cutoff = pd.DataFrame({date: fit.loadings.loc[share_class] for date, fit in fits.items()}).T
    betas = by_cutoff.loc[:, columns].reindex(pd.DatetimeIndex(selected)).set_axis(ledger.index)
    valid = np.isfinite(betas).all(axis=1)
    ledger["fit_status"] = np.where(selected.isna(), "no_snapshot_available", np.where(valid, "ok", "invalid_snapshot"))
    return betas.where(valid, axis=0)


def _realised_attribution(
    data: PreparedTrackRecord, panel: pd.DataFrame, betas: pd.DataFrame, eligible: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give QIS dated closing loadings, including a predecessor for the first report month."""
    grid = panel.index
    prior_closes = grid - pd.offsets.MonthEnd(1)
    qis_grid = prior_closes[:1].append(grid)
    closing_betas = betas.set_axis(prior_closes).reindex(qis_grid)
    loadings = {factor: closing_betas[factor].to_frame(data.share_class) for factor in panel}
    model = qis.LinearModel(x=panel.reindex(qis_grid),
                            y=data.returns["fund_excess"].reindex(qis_grid).to_frame(data.share_class),
                            loadings=loadings)
    sources = model.get_asset_factor_attribution(asset=data.share_class, add_total=True).loc[grid]
    residual, explained = model.get_factor_alpha(lag=1)
    monthly = data.returns.copy()
    monthly["explained_excess"] = explained.loc[grid, data.share_class].where(eligible)
    monthly["unexplained_excess"] = residual.loc[grid, data.share_class].where(eligible)
    # QIS prepends its total. Positional selection also supports a factor named 'Total'.
    contributions = sources.iloc[:, 1:].where(eligible, axis=0).set_axis(grid)
    if not np.allclose(sources.loc[eligible].iloc[:, 0], monthly.loc[eligible, "explained_excess"],
                       rtol=1e-12, atol=1e-14):
        raise ArithmeticError("factor contributions and explained excess return disagree")
    return monthly, contributions


def attribute_track_record(
    data: PreparedTrackRecord, *, window_months: int = 60, min_months: int = 36,
    training_vintages: Mapping[DateInput, PreparedTrackRecord] | None = None, close_time: time = time(),
) -> TrackRecordAttribution:
    """Explain realised monthly fund returns using the designated benchmark's opening exposures.

    Args:
        data: Prepared report inputs including realised returns and optional dated snapshots.
        window_months: Calendar months ending at the trailing OLS fit cutoff.
        min_months: Minimum complete fund, cash and designated-factor observations for OLS.
        training_vintages: Optional publication timestamp to full as-published prepared history.
            Each bundle supersedes the previous bundle and may contain revisions or missing
            observations. Without an archive, trailing OLS assumes each final observation
            was available at its observation month-end. Realised returns always come from data.
        close_time: Inclusive decision time on the prior calendar month-end, in the common
            timezone-naive clock of the inputs. Midnight is the default for date-only labels.

    Returns:
        Monthly realised contributions and coverage. An invalid scheduled OLS fit
        suspends attribution until a subsequent fit succeeds. Snapshot loadings stay
        in force between releases. The unexplained return includes any intercept.
    """
    if not isinstance(close_time, time) or close_time.tzinfo is not None:
        raise ValueError("close_time requires a timezone-naive time")
    grid = data.returns.index
    if not len(grid) or not grid.equals(pd.date_range(grid[0], periods=len(grid), freq="ME")):
        raise ValueError("attribution requires the complete ordered monthly calendar")
    name = data.attribution_benchmark
    if training_vintages is not None and (name is None or data.snapshots is not None):
        raise ValueError("training_vintages require a designated trailing OLS benchmark")
    decision_offset = pd.Timedelta(hours=close_time.hour, minutes=close_time.minute, seconds=close_time.second,
                                   microseconds=close_time.microsecond)
    opening_at = grid - pd.offsets.MonthEnd(1) + decision_offset
    ledger = pd.DataFrame(dict(opening_at=opening_at, fit_cutoff=pd.NaT, available_at=pd.NaT, training_vintage=pd.NaT,
                               last_training_month=pd.NaT, training_months=pd.array([pd.NA] * len(grid), dtype="Int64"),
                               fit_status="no_attribution_benchmark"), index=grid)
    ledger["comparison_included"] = data.sample["included"]
    if name is None:
        ledger["eligible"] = False
        ledger["status"] = ledger["fit_status"]
        monthly = data.returns.assign(explained_excess=np.nan, unexplained_excess=np.nan)
        betas = pd.DataFrame(index=grid)
        contributions = pd.DataFrame(index=grid)
        estimator, source, window, convention = "unavailable", "", "", "No attribution benchmark designated"
    else:
        panel = data.benchmark_returns[name]
        if not panel.index.equals(grid) or not data.attribution_inputs.index.equals(grid):
            raise ValueError("factor and realised inputs must share the monthly calendar")
        if data.snapshots is None:
            betas = _trailing_openings(data, panel.columns, ledger, window_months, min_months, training_vintages)
            estimator, source = "trailing OLS", data.return_definitions.at["fund", "source"]
            window = f"{window_months} calendar months, minimum {min_months} observations"
            convention = ("lagged historical reconstruction; final inputs assumed available at observation month-end"
                          if training_vintages is None else "latest input vintage published by the opening decision")
        else:
            history = data.snapshots
            betas = _snapshot_openings(history, data.share_class, panel.columns, ledger)
            estimator, source, window = history.estimator, history.source, history.fit_window
            convention = "latest fit cutoff published by the opening decision"
        complete = data.attribution_inputs["input_complete"]
        fit_ok = ledger["fit_status"].eq("ok")
        ledger["eligible"] = fit_ok & complete
        ledger["status"] = ledger["fit_status"].mask(fit_ok & ~complete, "missing_realised_inputs")
        monthly, contributions = _realised_attribution(data, panel, betas, ledger["eligible"])
    ledger["fit_age_days"] = (ledger["opening_at"] - ledger["fit_cutoff"]).dt.days.astype("Int64")
    return TrackRecordAttribution(benchmark=name, share_class=data.share_class, currency=data.currency,
                                  fee_basis=data.fee_basis, estimator=estimator, source=source, fit_window=window,
                                  availability_convention=convention, monthly=monthly, opening_betas=betas,
                                  contributions=contributions, ledger=ledger)
