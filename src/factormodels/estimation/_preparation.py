"""QIS-backed factor return and covariance preparation.

The OP EWMA estimator remains in OP. QIS has no single exported helper with
this exact sampling, annualisation and normalized-kernel contract,
so FM owns this small orchestration of its existing kernels.

Purpose: Prepare factor returns and factor covariance using existing QIS kernels.
Inputs: Dated factor prices, return-coordinate mapping, sampling frequency and EWMA settings.
Outputs: compute_returns_from_prices and estimate_factor_covariance return sampled returns and F.
Units: LOG factors use fractional log returns; DIFFERENCE factors keep point units and covariance uses their products.
Conditioning: Sample once, then let QIS centre at the cutoff or apply its normalized-return kernel.
Ownership: FM owns the orchestration contract; QIS owns conversion and covariance calculations.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import qis as qis
from qis import to_factor_returns


__all__ = []

_MAX_CLOSE_AGE_DAYS = 4


def _covariance_prices_at_cutoff(prices: pd.DataFrame, cutoff: pd.Timestamp | None) -> pd.DataFrame:
    """Extend the sampling grid to a cutoff just after the last observed close.

    Args:
        prices: Ordered factor prices already restricted to the fit history.
        cutoff: Calendar endpoint for the covariance estimate, if specified.

    Returns:
        The original panel or a new panel with its last row repeated at the cutoff.
    """
    if cutoff is None or prices.empty:
        return prices
    age_days = (cutoff.date() - prices.index[-1].date()).days
    if not 1 <= age_days <= _MAX_CLOSE_AGE_DAYS:
        return prices
    # QIS samples only through the final index label, even when a period has closed.
    return prices.reindex(prices.index.insert(len(prices), cutoff), method="ffill")


def compute_returns_from_prices(prices: pd.DataFrame,
                                returns_freq: Optional[str] = 'ME',
                                drop_first: bool = True,
                                is_first_zero: bool = False,
                                is_log_returns: bool = True,
                                factor_return_types: Optional[dict] = None
                                ) -> pd.DataFrame:
    """Sample factor changes in their declared coordinates before any centring."""
    convert = qis.to_returns if factor_return_types is None else to_factor_returns
    options = ({"is_log_returns": is_log_returns} if factor_return_types is None else
               {"return_types": factor_return_types})
    return convert(prices=prices, **options, is_first_zero=is_first_zero,
                   drop_first=drop_first, freq=returns_freq)


def estimate_factor_covariance(prices: pd.DataFrame,
                                returns_freq: str = 'W-WED',
                                span: int = 52,
                                is_apply_vol_normalised_returns: bool = False,
                                demean: bool = True,
                                apply_an_factor: bool = True,
                                factor_return_types: Optional[dict] = None,
                                ) -> pd.DataFrame:
    """Estimate the final QIS EWMA covariance from the supplied price history.

    The first price has no preceding observation. All subsequent changes go
    directly to QIS. The centred estimate uses each column's observed weights
    and its weighted mean at the cutoff. Missing observations still age the
    earlier returns. On a common grid this agrees with pandas ewm().cov().
    In the centred estimate, a factor keeps a zero row and column until its
    second sampled return. The estimate then uses all observed returns.

    This is a full-panel current fit. Slice prices first for a historical cutoff.
    For covariance alone, current and rolling fits repeat the last close at the
    cutoff before sampling if it falls one to four calendar days earlier.
    Volatility normalization uses the QIS kernel that, since qis 5.31.0, seeds each
    volatility with its column's first finite squared return, not a full-array statistic.

    Args:
        prices: Date-by-ticker price panel with an ordered DatetimeIndex. Prices
            should represent the intended total-return convention.
        returns_freq: Frequency for sampling log returns, default 'W-WED'.
        span: EWMA span in sampled return observations. Decay is
            1 - 2 / (span + 1); span is not a half-life or a fixed window length.
        is_apply_vol_normalised_returns: Select the QIS normalized-return kernel,
            which reconstructs covariance using EWMA volatilities. This does not
            shrink covariance toward an identity matrix.
        demean: Centre the ordinary covariance at the cutoff. False requests
            raw second moments. The QIS volatility-normalised kernel uses
            observed returns and has no separate centring argument.
        apply_an_factor: Multiply by the annualization factor inferred from the
            sampled return index. False leaves per-observation covariance units.
        factor_return_types: Optional exact per-column QIS return types; None retains log returns.

    Returns:
        Square covariance DataFrame on the price tickers, using the last sampled
        return state. Units are fractional log-return squared, annualized when
        apply_an_factor is True.
    """
    returns = compute_returns_from_prices(prices=prices, returns_freq=returns_freq,
                                          factor_return_types=factor_return_types)
    x = returns.to_numpy()
    if is_apply_vol_normalised_returns:
        covar_tensor, _, _ = qis.compute_ewm_covar_tensor_vol_norm_returns(
            a=x, span=span, nan_backfill=qis.NanBackfill.ZERO_FILL)
        covar_t = covar_tensor[-1]
    else:
        covar_t = qis.compute_ewm_covar(
            a=x, span=span, mean_adj_type=qis.MeanAdjType.EWMA if demean else qis.MeanAdjType.NONE,
            nan_backfill=qis.NanBackfill.ZERO_FILL)

    # Only the centred estimate needs two observations for its divisor.
    minimum = 2 if demean and not is_apply_vol_normalised_returns else 1
    inactive = (returns.count() < minimum).to_numpy()
    if inactive.any():
        covar_t[inactive, :] = 0.0
        covar_t[:, inactive] = 0.0

    if apply_an_factor:
        an_factor = qis.infer_annualisation_factor_from_df(data=returns)
    else:
        an_factor = 1.0
    current_covar = pd.DataFrame(an_factor * covar_t, columns=returns.columns,
                                 index=returns.columns)
    return current_covar
