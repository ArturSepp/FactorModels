"""Prepare selected residual correlation and reuse unchanged rolling observations.

Purpose: Prepare selected residual correlation and reuse unchanged rolling observations.
Inputs: Annual-scaled residual histories, native-cadence metadata and marginal residual variances.
Outputs: Prepared FL residual correlation and snapshots sharing an unchanged correlation observation.
Units: Correlations are dimensionless; metadata records scaling from native return observations.
Conditioning: Estimate positive-risk assets only, keep unfitted assets independent and preserve observation-date reuse.
Ownership: FL owns residual estimation; FM supplies policy, cadence, scaling and container orchestration.
"""
from __future__ import annotations

from dataclasses import replace
from numbers import Real
import numpy as np
import pandas as pd
import qis
from factorlasso import CurrentFactorCovarData, ResidualCorrelationData, ResidualType

from factormodels.analytics.models import _RESIDUAL_TYPES

__all__: list[str] = []

def _validate_residual_type(residual_type: str) -> None:
    """Validate the supported residual covariance policies."""
    if residual_type not in _RESIDUAL_TYPES:
        raise ValueError(f"residual_type must be one of {_RESIDUAL_TYPES}, got {residual_type!r}")


def _residual_policy(
    residual_type: str, residual_corr_weight: float, residual_shrinkage: float | None,
) -> tuple[str, float, dict]:
    """Return the named FM policy, effective retention and FactorLasso assembly keywords.

    FM snapshots store the applied retention in schema 1. Use FactorLasso's named
    shrinkage mode when available. Earlier supported versions expose the identical
    mixture through empirical retention. Both paths delegate all risk assembly.
    """
    kind = getattr(residual_type, "value", residual_type)
    _validate_residual_type(kind)
    if not np.isfinite(residual_corr_weight) or not 0 <= residual_corr_weight <= 1:
        raise ValueError("residual_corr_weight must be finite and in [0, 1]")
    if kind in ("orthogonal", "shrinkage") and residual_corr_weight != 1.:
        raise ValueError(f"{kind} requires residual_corr_weight=1")
    if kind == "shrinkage":
        amount = .5 if residual_shrinkage is None else residual_shrinkage
        if isinstance(amount, bool) or not isinstance(amount, Real) or not 0 <= amount <= 1:
            raise ValueError("residual_shrinkage must be finite and in [0, 1]")
        retention = 1. - float(amount)
        if hasattr(ResidualType, "SHRINKAGE"):
            return kind, retention, dict(residual_type=kind, residual_shrinkage=float(amount))
        return kind, retention, dict(residual_type="empirical", residual_corr_weight=retention)
    if residual_shrinkage is not None:
        raise ValueError("residual_shrinkage requires residual_type='shrinkage'")
    return kind, residual_corr_weight, dict(residual_type=kind, residual_corr_weight=residual_corr_weight)


def _reuse_residual_correlation(
    current: CurrentFactorCovarData, previous_residual: ResidualCorrelationData | None,
) -> tuple[CurrentFactorCovarData, ResidualCorrelationData]:
    """Reuse a correlation observation without freezing the current marginal variances."""
    prepared = current.residual_correlation
    if (previous_residual is not None
            and prepared.observation_date == previous_residual.observation_date
            and prepared.frequency == previous_residual.frequency
            and prepared.span == previous_residual.span
            and prepared.correlation.index.equals(previous_residual.correlation.index)
            and prepared.asset_metadata.equals(previous_residual.asset_metadata)):
        prepared = previous_residual
        current = replace(current, residual_correlation=prepared)
    return current, prepared


def _prepare_residual_correlation(
    residuals: pd.DataFrame, metadata: pd.DataFrame, last_residual_vars: pd.Series,
    estimation_date: pd.Timestamp, residual_covar_freq: str | None,
    residual_covar_span: float | None,
) -> ResidualCorrelationData:
    """Delegate common-grid estimation and restore independent zero-risk output assets."""
    from factorlasso import estimate_residual_correlation

    annualisation = (qis.get_annualisation_conversion_factor(residual_covar_freq, 'YE')
                     if residual_covar_freq is not None else None)
    # A reindexed output universe can contain assets with no fitted history. Their
    # zero marginal residual variance makes correlation undefined but contributes no
    # covariance; estimate the supported block and keep those assets independent.
    positive_risk = last_residual_vars.index[last_residual_vars.gt(0)]
    if positive_risk.empty:
        raise ValueError('Empirical residual correlation needs positive residual risk')
    has_zero_risk = len(positive_risk) != len(residuals.columns)
    fitted_correlation = estimate_residual_correlation(
        residuals=residuals[positive_risk] if has_zero_risk else residuals,
        metadata=metadata.loc[positive_risk] if has_zero_risk else metadata,
        estimation_date=estimation_date,
        frequency=residual_covar_freq, span=residual_covar_span,
        periods_per_year=annualisation,
    )
    if has_zero_risk:
        names = residuals.columns
        correlation = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
        correlation.loc[positive_risk, positive_risk] = fitted_correlation.correlation
        fitted_correlation = replace(
            fitted_correlation, correlation=correlation,
            residual_returns=fitted_correlation.residual_returns.reindex(
                columns=names, fill_value=0.0),
            asset_metadata=metadata,
        )
    return fitted_correlation
