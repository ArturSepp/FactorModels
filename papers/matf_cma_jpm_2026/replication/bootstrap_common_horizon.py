"""Complete calendar-return panels for the reconstructed frontier experiment.

The frozen estimation panel retains economic return levels. The model exports the
FX-adjusted return dictionary, not the demeaned arrays used inside a regression.
PE unsmoothing fits coefficients on adjusted data but inverts raw return levels.
These inputs remain conditional on that frozen preprocessing; never unsmooth again.

The moment convention is annualized log mean plus half the annualized period
variance. It is an explicitly declared second-order arithmetic-CMA bridge, not an
exact expected compounded annual return. Quarter risk is four times quarter
covariance; serial dependence can make actual annual-holding variance different.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import qis


PERIODS_PER_YEAR = {"ME": 12, "QE": 4}
# Economic-means audit records of earlier, archived snapshots, keyed by the hashes of the licensed
# return panel they audit. They are private provenance and live in bootstrap_panel_audits.json
# beside this module; a checkout without that file holds neither the records nor the panels.
_AUDITS_FILE = Path(__file__).with_name("bootstrap_panel_audits.json")
_ECONOMIC_MEANS_AUDITS = ({(entry["panel_sha256"], entry["value_sha256"]): entry["record"]
                           for entry in json.loads(_AUDITS_FILE.read_text(encoding="utf-8"))}
                          if _AUDITS_FILE.exists() else {})

@dataclass(frozen=True)
class CommonHorizonData:
    """One complete aligned grid; columns retain frozen asset/factor order."""

    assets: pd.DataFrame
    factors: pd.DataFrame
    annualization_factor: int
    frequency: str
    audit: dict


def _validate_frame(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{name} must be a nonempty DataFrame")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must have a DatetimeIndex")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} dates must be unique and increasing")
    if not frame.columns.is_unique:
        raise ValueError(f"{name} columns must be unique")
    if np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError(f"{name} contains infinite observations")


def _frame_digest(frame: pd.DataFrame) -> str:
    """Hash economic values, labels and observation dates for draw provenance."""
    content = frame.to_csv(float_format="%.17g", lineterminator="\n")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _period_factor_returns(navs: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """Use actual last NAV observations, never skip a missing endpoint value."""
    # qis.to_returns owns the log-return conversion. The explicit endpoint
    # selector prevents pandas.last from silently skipping a missing final NAV.
    endpoints = navs.resample(frequency).agg(lambda s: s.iloc[-1] if len(s) else np.nan)
    if (navs <= 0).any().any():
        raise ValueError("factor NAVs must be strictly positive where observed")
    final_end = endpoints.index[-1]
    last_weekday = pd.offsets.BMonthEnd().rollback(final_end)
    if navs.index[-1].normalize() < last_weekday:
        endpoints.iloc[-1] = np.nan
    return qis.to_returns(
        prices=endpoints, freq=None, is_log_returns=True,
        is_first_zero=False, drop_first=False, ffill_nans=False,
    )


def build_common_horizon(inputs, frequency: str = "QE") -> CommonHorizonData:
    """Aggregate native returns before intersecting one contiguous joint sample.

    ME uses only native-monthly assets. QE requires three monthly observations
    per calendar quarter and retains each native-quarterly observation once.
    Incomplete boundary periods are excluded and audited; an internal gap is
    rejected because compressing it would corrupt stationary-block adjacency.
    """
    if frequency not in PERIODS_PER_YEAR:
        raise ValueError("frequency must be ME or QE")
    returns = inputs.require_panel("asset_excess_logreturns").copy()
    navs = inputs.require_panel("factor_navs").copy()
    _validate_frame(returns, "asset returns")
    _validate_frame(navs, "factor NAVs")
    if not returns.index.is_month_end.all():
        raise ValueError("native asset grid must use calendar month ends")
    assets = inputs.assets
    if not assets.index.is_unique or not returns.columns.equals(assets.index):
        raise ValueError("native return columns must equal the ordered asset universe")
    native = assets["frequency"]
    if not native.isin(PERIODS_PER_YEAR).all():
        raise ValueError("native frequencies must all be ME or QE")
    factors_order = inputs.factor_covar.columns
    if not navs.columns.equals(factors_order):
        raise ValueError("factor NAV columns must equal the ordered factor universe")
    chosen = assets.index if frequency == "QE" else assets.index[native == "ME"]
    if len(chosen) == 0:
        raise ValueError("no native-monthly assets are available")
    by_asset = {}
    period_counts = {}
    for ticker in chosen:
        series = returns[ticker]
        if native.loc[ticker] == "QE":
            if series.loc[~series.index.is_quarter_end].notna().any():
                raise ValueError(f"quarterly asset {ticker!r} has non-quarter observations")
            by_asset[ticker] = series.resample("QE").last()
            period_counts[ticker] = series.resample("QE").count()
        elif frequency == "QE":
            by_asset[ticker] = series.resample("QE").sum(min_count=3)
            period_counts[ticker] = series.resample("QE").count()
        else:
            by_asset[ticker] = series.copy()
            period_counts[ticker] = series.notna().astype(int)
    asset_panel = pd.DataFrame(by_asset).reindex(columns=chosen)
    factor_panel = _period_factor_returns(navs, frequency).reindex(asset_panel.index)
    complete = asset_panel.notna().all(axis=1) & factor_panel.notna().all(axis=1)
    dates = asset_panel.index[complete]
    if len(dates) < 2:
        raise ValueError("fewer than two complete common observations")
    expected_dates = pd.date_range(dates[0], dates[-1], freq=frequency)
    if not dates.equals(expected_dates):
        missing = expected_dates.difference(dates).strftime("%Y-%m-%d").tolist()
        raise ValueError(f"internal missing common periods: {missing}; do not compress gaps")
    excluded = []
    for date in asset_panel.index[~complete]:
        excluded.append({
            "date": date.strftime("%Y-%m-%d"),
            "missing_assets": asset_panel.columns[asset_panel.loc[date].isna()].tolist(),
            "missing_factors": factor_panel.columns[factor_panel.loc[date].isna()].tolist(),
            "observed_asset_period_counts": {
                str(t): int(period_counts[t].loc[date]) for t in chosen
            },
        })
    final_assets = asset_panel.loc[dates].copy()
    final_factors = factor_panel.loc[dates].copy()
    manifest = getattr(inputs, "manifest", {})
    hashes = manifest.get("file_sha256", {})
    source_return_digest = _frame_digest(returns)
    means_provenance = _ECONOMIC_MEANS_AUDITS.get(
        (hashes.get("asset_excess_logreturns.csv"), source_return_digest))
    if means_provenance is None and "economic_means_audit" in manifest:
        recorded = manifest["economic_means_audit"]
        if (recorded.get("economic_means_retained") is True
                and recorded.get("exported_panel_sha256") == hashes.get("asset_excess_logreturns.csv")
                and recorded.get("workbook_sha256") == manifest.get("source_workbook_sha256")):
            means_provenance = recorded
    means_audited = means_provenance is not None
    audit = {
        "snapshot": getattr(inputs, "tag", manifest.get("tag", "synthetic_or_unversioned")),
        "frequency": frequency,
        "annualization_factor": PERIODS_PER_YEAR[frequency],
        "n_observations": len(dates),
        "n_assets": len(chosen),
        "n_factors": len(final_factors.columns),
        "start": dates[0].strftime("%Y-%m-%d"),
        "end": dates[-1].strftime("%Y-%m-%d"),
        "contiguous": True,
        "native_frequencies": native.loc[chosen].to_dict(),
        "excluded_assets": assets.index.difference(chosen, sort=False).tolist(),
        "excluded_periods": excluded,
        "source_file_sha256": copy.deepcopy(hashes),
        "source_panel_value_sha256": {
            "asset_excess_logreturns": source_return_digest,
            "factor_navs": _frame_digest(navs),
        },
        "common_panel_sha256": {
            "assets": _frame_digest(final_assets), "factors": _frame_digest(final_factors),
        },
        "economic_means_verified": means_audited,
        "economic_means_provenance": copy.deepcopy(means_provenance),
        "preprocessing_reestimated": False,
        "mean_convention": "s * weighted_mean(log excess) + 0.5 * s * weighted_variance(log excess)",
        "covariance_convention": "s * period covariance; not exact compounded annual-holding covariance",
    }
    # Keep manifests immediately JSON serializable, including strict finite JSON.
    json.dumps(audit, allow_nan=False)
    return CommonHorizonData(final_assets, final_factors, PERIODS_PER_YEAR[frequency], frequency, audit)


# qis covariance estimators implement EWMA/dynamic risk norms; this research
# bridge needs the explicitly declared unbiased common-observation sample norm.
# NumPy's weighted sample covariance supplies that norm without another estimator.
def annualized_log_moments(
    data: pd.DataFrame,
    annualization_factor: int,
    weights: Optional[np.ndarray] = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Complete-case annualized sample risk and second-order arithmetic excess mean.

    Optional observation weights are shared by all columns. Covariance uses
    NumPy's unbiased aweights correction (ddof=1); it is not the nominal-span
    EWMA population norm used by the model fit.
    """
    values = data.to_numpy(dtype=float)
    if values.ndim != 2 or len(values) < 2 or values.shape[1] == 0:
        raise ValueError("moments require at least two observations and one column")
    if not np.isfinite(values).all():
        raise ValueError("moments require complete finite observations; no NaN-to-zero repair")
    if annualization_factor not in (1, 4, 12):
        raise ValueError("annualization_factor must be 1 (period units), 4 or 12")
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(values),) or not np.isfinite(weights).all():
            raise ValueError("weights must be finite and match the observation count")
        if (weights < 0).any() or np.count_nonzero(weights) < 2:
            raise ValueError("weights must be nonnegative with at least two positive values")
        weights = weights / weights.sum()
    covariance = np.atleast_2d(np.cov(values, rowvar=False, ddof=1, aweights=weights))
    annual_covariance = annualization_factor * covariance
    annual_mean = annualization_factor * np.average(values, axis=0, weights=weights)
    arithmetic_mean = annual_mean + 0.5 * np.diag(annual_covariance)
    return (
        pd.Series(arithmetic_mean, index=data.columns, name="arithmetic_excess_mean"),
        pd.DataFrame(annual_covariance, index=data.columns, columns=data.columns),
    )


def paired_bootstrap_indices(
    panel: CommonHorizonData, num_samples: int, block_size: int = 4, seed: int = 42,
) -> np.ndarray:
    """qis-generated circular stationary indices; shape observations by draws."""
    if num_samples < 1 or block_size < 1:
        raise ValueError("num_samples and mean block_size must be positive integers")
    if not isinstance(num_samples, (int, np.integer)) or not isinstance(block_size, (int, np.integer)):
        raise ValueError("num_samples and block_size must be integers")
    if not panel.assets.index.equals(panel.factors.index):
        raise ValueError("asset and factor indices must align for paired resampling")
    return qis.generate_bootstrapped_indices(
        num_data_index=len(panel.assets), bootstrap_type=qis.BootstrapType.STATIONARY,
        num_samples=num_samples, index_length=len(panel.assets), block_size=block_size,
        min_block_size=1, seed=seed,
    )
