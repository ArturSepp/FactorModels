"""Materialize FL estimates into FM-owned completed annual moments.

FL owns residual covariance assembly and historical residual-alpha estimation.
This boundary copies its exact outputs, native cadence/scaling evidence and
observation/availability dates. Inspection of the resulting FM objects needs
neither an FL container nor estimation. No annualisation is inferred or repeated.

Purpose: Materialise completed FM contracts at the FactorLasso estimation boundary.
Inputs: FL fitted containers or supplied moments, cutoffs, residual policy and coordinate metadata.
Outputs: Snapshots, historical-alpha estimates and prepared diagnostics contain no retained FL container.
Units: F, R and Sigma retain annual native coordinates; alpha and residual-history scaling remain explicit.
Conditioning: Copy exact selected and reference covariance views once; never infer or repeat annualisation.
Ownership: FL assembles covariance and estimates alpha; FM materialises results for analytics and reports.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Mapping

import numpy as np
import pandas as pd
from factorlasso import (
    CurrentFactorCovarData, RollingFactorCovarData, ResidualCorrelationData,
    get_clusters_by_freq, get_linkages_by_freq, get_cutoffs_by_freq,
)

from factormodels.analytics.models import (
    FactorModelSnapshot, RollingFactorModel, PreparedSnapshotDiagnostics,
)
from factormodels.estimation._residuals import _residual_policy
from factormodels.estimation._result_evidence import residual_target_evidence, clustering_leaf_evidence

__all__ = ['snapshots_from_factorlasso', 'snapshot_from_moments',
           'estimate_historical_alpha', 'prepare_snapshot_diagnostics']


def _materialize(
    data: CurrentFactorCovarData, *, cutoff: pd.Timestamp, residual_type: str,
    residual_var_weight: float = 1., residual_corr_weight: float = 1.,
    residual_shrinkage: float | None = None, factor_return_types: dict | None = None, factor_groups: dict | None = None,
    provenance: dict | None = None,
) -> FactorModelSnapshot:
    """Copy exact upstream outputs once, retaining no upstream object."""
    cutoff = pd.Timestamp(cutoff)
    residual_type, retention, options = _residual_policy(residual_type, residual_corr_weight, residual_shrinkage)
    if data.estimation_date is not None and pd.Timestamp(data.estimation_date) != cutoff:
        raise ValueError('fitted data estimation_date must equal cutoff')
    # Preserve filtered-universe FL targets: never rebuild the raw fitted object
    # for risk assembly (dataclasses.replace would lose FL's init=False targets).
    options["residual_var_weight"] = residual_var_weight
    residual = data.get_residual_covar(**options)
    covariance = data.get_y_covar(**options)
    reference = data.get_y_covar(residual_type='orthogonal', residual_var_weight=1.)
    diagnostics = None
    if {'r2', 'insample_alpha'}.issubset(data.y_variances.columns):
        # FL supplies display order and raw volatilities. No alpha span is selected
        # at materialization: its no-history path supplies the span-free columns.
        diagnostics = replace(data, residuals=None).get_snapshot().drop(columns='stat_alpha')
    corr = data.residual_correlation
    corr_metadata = None if corr is None else dict(
        residual_returns=corr.residual_returns, asset_metadata=corr.asset_metadata,
        frequency=corr.frequency, span=corr.span, observation_date=corr.observation_date,
        estimation_date=corr.estimation_date, schema_version=corr.schema_version,
    )
    cluster_maps = None if data.clusters is None else get_clusters_by_freq(data.clusters)
    linkage_maps = None if data.linkages is None else get_linkages_by_freq(data.linkages)
    targets, target_assets = residual_target_evidence(data)
    return FactorModelSnapshot(
        loadings=data.y_betas, factor_covariance=data.x_covar,
        fit_statistics=data.y_variances, fit_diagnostics=diagnostics,
        residual_covariance=residual, asset_covariance=covariance,
        raw_diagonal_reference_covariance=reference, cutoff=cutoff,
        residual_type=residual_type, residual_var_weight=residual_var_weight,
        residual_corr_weight=retention, factor_return_types=factor_return_types,
        factor_groups=factor_groups, provenance=provenance,
        residuals=data.residuals, residual_metadata=data.residual_metadata,
        residual_correlation=None if corr is None else corr.correlation,
        residual_correlation_metadata=corr_metadata,
        clusters=data.clusters, linkages=data.linkages, cutoffs=data.cutoffs,
        derived_signs=data.derived_signs,
        clusters_by_frequency=cluster_maps,
        linkages_by_frequency=linkage_maps,
        cutoffs_by_frequency=None if data.cutoffs is None else get_cutoffs_by_freq(data.cutoffs),
        clustering_source_assets=clustering_leaf_evidence(
            cluster_maps, linkage_maps, memberships=data.clusters, residual_metadata=data.residual_metadata),
        residual_cluster_targets=targets, residual_target_source_assets=target_assets,
    )


def snapshots_from_factorlasso(
    raw: CurrentFactorCovarData | RollingFactorCovarData | Mapping[pd.Timestamp, CurrentFactorCovarData], *,
    residual_type: str, residual_var_weight: float = 1., residual_corr_weight: float = 1.,
    residual_shrinkage: float | None = None, factor_return_types: dict | None = None, factor_groups: dict | None = None,
    provenance: dict | None = None,
) -> RollingFactorModel:
    """Select a residual policy and materialize raw FL data into dated FM results.

    A single FL result requires an estimation date; dated mappings may supply a
    missing date. Existing dates must agree with keys. Filtered FL block targets
    are consumed by FL before copying. No input container is mutated or retained.

    Args:
        raw: One fitted FL result, a rolling container, or a nonempty dated mapping.
        residual_type: Required selected residual covariance policy.
        residual_var_weight: Nonnegative multiplier on the selected residual block.
        residual_corr_weight: Correlation retention for empirical or cluster policies.
        residual_shrinkage: Fraction moved to the diagonal for shrinkage, default 0.5.
        factor_return_types: Exact native factor coordinate map; omitted means LOG.
        factor_groups: Optional provider-neutral factor-group declarations.
        provenance: Caller-owned plain metadata; absent information is not reconstructed.

    Returns:
        RollingFactorModel: Owned completed snapshots with selected annual covariance.

    Raises:
        ValueError: If data, dates, labels or the selected covariance policy are invalid.
    """
    if isinstance(raw, CurrentFactorCovarData):
        if raw.estimation_date is None:
            raise ValueError('single raw result requires estimation_date or a dated mapping')
        raw = {raw.estimation_date: raw}
    elif isinstance(raw, RollingFactorCovarData):
        raw = raw.data
    if not isinstance(raw, Mapping) or not raw or not all(
            isinstance(value, CurrentFactorCovarData) for value in raw.values()):
        raise ValueError('raw must contain dated FactorLasso fitted results')
    dates = [pd.Timestamp(date) for date in raw]
    if len(set(dates)) != len(dates):
        raise ValueError('raw FactorLasso data has duplicate normalized dates')
    return RollingFactorModel({date: _materialize(
        value, cutoff=date, residual_type=residual_type, residual_var_weight=residual_var_weight,
        residual_corr_weight=residual_corr_weight, residual_shrinkage=residual_shrinkage,
        factor_return_types=factor_return_types,
        factor_groups=factor_groups, provenance=provenance,
    ) for date, value in zip(dates, raw.values())})


def snapshot_from_moments(
    betas: pd.DataFrame, factor_covariance: pd.DataFrame, residual_variances: pd.Series, *,
    date: pd.Timestamp, residual_correlation: ResidualCorrelationData | None = None,
    residual_type: str = 'orthogonal', residual_var_weight: float = 1.,
    residual_corr_weight: float = 1., residual_shrinkage: float | None = None,
    factor_return_types: dict | None = None,
    factor_groups: dict | None = None, provenance: dict | None = None,
    fit_statistics: pd.DataFrame | None = None,
    clusters: pd.Series | None = None,
    linkages: pd.DataFrame | None = None,
    cutoffs: pd.Series | None = None,
    residuals: pd.DataFrame | None = None,
) -> FactorModelSnapshot:
    """Prepare supplied annual moments using FL's canonical risk assembly.

    Minimal inputs do not invent histories, fit R-squared or in-sample alpha.
    Optional prepared FL residual dependence is consumed here and stored as plain
    fields with separate observation and estimation dates. Select its policy
    explicitly. Supplying r2 and insample_alpha enables the same span-free
    diagnostic table as a fit. Cluster memberships populate the per-frequency views.

    Args:
        betas: Asset-by-factor loadings in the declared native factor coordinates.
        factor_covariance: Annual factor covariance aligned to the loading columns.
        residual_variances: Raw annual variances aligned to the loading rows.
        date: Information cutoff for these supplied moments.
        residual_correlation: Optional prepared FL correlation with availability metadata.
        residual_type: Orthogonal, empirical, shrinkage or cluster residual policy.
        residual_var_weight: Nonnegative multiplier on the selected residual block.
        residual_corr_weight: Correlation retention for empirical residual risk.
        residual_shrinkage: Fraction moved to the diagonal for shrinkage, default 0.5.
        factor_return_types: Exact factor coordinate map; omitted means LOG.
        factor_groups: Optional provider-neutral factor groups.
        provenance: Plain caller-supplied units, dates and source metadata.
        fit_statistics: Optional table in loading row order with residual_var equal
            to residual_variances and any additional fit statistics.
        clusters: Optional asset-indexed memberships with frequency prefixes.
        linkages: Optional linkage rows indexed by frequency and merge step.
        cutoffs: Optional cluster cut distances indexed by frequency.
        residuals: Optional dated residual history in loading row order by column,
            ending no later than date.

    Returns:
        FactorModelSnapshot: Completed annual moments with no invented fit history.

    Raises:
        ValueError: If labels, moments, dates or covariance policy are inconsistent.
    """
    if fit_statistics is None:
        fit_statistics = residual_variances.rename('residual_var').to_frame()
    elif (
        not isinstance(fit_statistics, pd.DataFrame)
        or not fit_statistics.index.equals(betas.index)
        or list(fit_statistics.columns).count('residual_var') != 1
        or not residual_variances.index.equals(betas.index)
        or not np.array_equal(fit_statistics['residual_var'].to_numpy(), residual_variances.to_numpy())
    ):
        raise ValueError('fit_statistics must match loading rows and its residual_var must equal residual_variances')
    data = CurrentFactorCovarData(
        x_covar=factor_covariance, y_betas=betas,
        y_variances=fit_statistics, clusters=clusters, linkages=linkages, cutoffs=cutoffs, residuals=residuals,
        estimation_date=pd.Timestamp(date), residual_correlation=residual_correlation,
    )
    return _materialize(data, cutoff=date, residual_type=residual_type,
                        residual_var_weight=residual_var_weight, residual_corr_weight=residual_corr_weight,
                        residual_shrinkage=residual_shrinkage, factor_return_types=factor_return_types,
                        factor_groups=factor_groups, provenance=provenance)


def _alpha_inputs(snapshot: FactorModelSnapshot) -> CurrentFactorCovarData:
    """Reconstruct only the plain fields required by FL alpha/display methods."""
    if not isinstance(snapshot, FactorModelSnapshot):
        raise TypeError('snapshot must be a completed FactorModelSnapshot')
    return CurrentFactorCovarData(
        x_covar=snapshot.factor_covariance, y_betas=snapshot.loadings,
        y_variances=snapshot.fit_statistics, estimation_date=snapshot.cutoff,
        residuals=snapshot.residuals, residual_metadata=snapshot.residual_metadata,
    )


def estimate_historical_alpha(
    snapshot: FactorModelSnapshot, *, alpha_span: int | dict[str, int] = 120,
    asset_frequencies: str | pd.Series | None = None, default_freq: str = 'ME',
) -> pd.Series:
    """Delegate historical alpha to FL with unchanged spans, gaps and scaling.

    Scalar and cadence-map paths preserve FL semantics, including its native
    frequency metadata fallback. Without history, preserve FL get_snapshot's
    in-sample-alpha fallback; if neither source exists, raise ValueError.

    Args:
        snapshot: Completed model carrying residual history or full fit statistics.
        alpha_span: EWMA observations, scalar or a map from cadence to span.
        asset_frequencies: Optional common cadence or asset-indexed cadence overrides.
        default_freq: Fallback cadence when native metadata and overrides are absent.

    Returns:
        pd.Series: Asset-indexed historical alpha in producer-declared annual return units.

    Raises:
        ValueError: If neither residual history nor in-sample alpha is available.
        TypeError: If snapshot is not a completed FactorModelSnapshot.
    """
    raw = _alpha_inputs(snapshot)
    if raw.residuals is not None:
        return raw.estimate_alpha(alpha_span=alpha_span, asset_frequencies=asset_frequencies,
                                  default_freq=default_freq)
    if {'r2', 'insample_alpha'}.issubset(raw.y_variances.columns):
        return raw.get_snapshot(alpha_span=alpha_span, asset_frequencies=asset_frequencies,
                                default_freq=default_freq)['stat_alpha']
    raise ValueError('historical alpha unavailable: no residual history or in-sample fit diagnostics')


def prepare_snapshot_diagnostics(
    snapshot: FactorModelSnapshot, *, alpha_span: int | dict[str, int] = 120,
    asset_frequencies: str | pd.Series | None = None, default_freq: str = 'ME',
) -> PreparedSnapshotDiagnostics:
    """Prepare explicit alpha and selected-risk display inputs for pure consumers.

    The table preserves FL's display column order when full fit diagnostics exist.
    Minimal moments expose their supplied statistics with unavailable stat_alpha
    as NaN. No fabricated R-squared, history, or in-sample alpha is added.

    Args:
        snapshot: Completed model supplying fit evidence and selected annual covariance.
        alpha_span: EWMA observations, scalar or a map from cadence to span.
        asset_frequencies: Optional common cadence or asset-indexed cadence overrides.
        default_freq: Fallback cadence for assets without native metadata or overrides.

    Returns:
        PreparedSnapshotDiagnostics: Dated display table, alpha settings and source/
        availability flags. Total and residual volatility use selected covariance.

    Raises:
        TypeError: If snapshot is not a completed FactorModelSnapshot.
    """
    raw = _alpha_inputs(snapshot)
    settings = dict(alpha_span=alpha_span, asset_frequencies=asset_frequencies, default_freq=default_freq)
    full = {'r2', 'insample_alpha'}.issubset(raw.y_variances.columns)
    available = raw.residuals is not None or full
    source = 'residual_history' if raw.residuals is not None else ('insample_alpha' if full else 'unavailable')
    if full:
        table = raw.get_snapshot(**settings)
    else:
        table = pd.concat([raw.y_betas, raw.y_variances, raw.get_model_vols()], axis=1)
        table['stat_alpha'] = estimate_historical_alpha(snapshot, **settings) if available else np.nan
    table['total_vol'] = np.sqrt(np.diag(snapshot.asset_covariance))
    table['resid_vol'] = np.sqrt(np.diag(snapshot.residual_covariance))
    return PreparedSnapshotDiagnostics(table, cutoff=snapshot.cutoff, alpha_settings=settings,
                                       alpha_source=source, alpha_available=available)
