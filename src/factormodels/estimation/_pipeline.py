"""Fit and assemble one factor model from histories supplied by the estimator.

Purpose: Compute the annual factor covariance, fit each cadence and merge the fitted components.
Inputs: Factor prices and asset returns through one cutoff, a working LassoModel and fit settings.
Outputs: CurrentFactorCovarData with labelled loadings, diagnostics, clusters and residual histories.
Units: Loadings use native coordinates. Covariance, variances, intercepts and residuals use annual scales.
Conditioning: Preserve cadence order, structural gaps, unconstrained signs and the chosen residual policy.
Ownership: FactorModels combines QIS factor covariance with FactorLasso fits and data containers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import qis
from factorlasso import CurrentFactorCovarData, LassoModel, VarianceColumns

from factormodels.estimation._frequency import _FrequencyFitResult, _fit_lasso_frequency, _model_for_frequency
from factormodels.estimation._preparation import _covariance_prices_at_cutoff, estimate_factor_covariance
from factormodels.estimation._residuals import _prepare_residual_correlation, _validate_residual_type

__all__ = []


def _fit_at_cutoff(
    risk_factor_prices: pd.DataFrame,
    asset_returns_dict: dict[str, pd.DataFrame],
    lasso_model: LassoModel,
    *,
    estimation_date: pd.Timestamp,
    assets: list[str] | pd.Index | None = None,
    x_covar: pd.DataFrame | None = None,
    factor_returns_freq: str = "W-WED",
    factor_covar_span: int = 52,
    is_apply_vol_normalised_returns: bool = False,
    precomputed_clusters: dict[str, pd.Series] | None = None,
    precomputed_linkages: dict[str, np.ndarray] | None = None,
    precomputed_cutoffs: dict[str, float] | None = None,
    factor_return_types: dict | None = None,
    residual_type: str = "orthogonal",
    residual_covar_freq: str | None = None,
    residual_covar_span: float | None = None,
    reg_lambda_freq_dict: dict[str, float] | None = None,
) -> CurrentFactorCovarData:
    """Combine the three fitting stages for one validated history.

    Args:
        risk_factor_prices: Observed factor levels through the cutoff.
        asset_returns_dict: Disjoint return panels by cadence through the cutoff.
        lasso_model: Working model for the cadence fits.
        estimation_date: Information cutoff and covariance sampling endpoint.
        assets: Output universe in the requested order.
        x_covar: Optional supplied annual factor covariance.
        factor_returns_freq: Sampling cadence of the factor covariance.
        factor_covar_span: EW span in that cadence.
        is_apply_vol_normalised_returns: Select QIS volatility normalisation.
        precomputed_clusters: Optional membership assignments by cadence.
        precomputed_linkages: Trees for those assignments.
        precomputed_cutoffs: Cut distances for those trees.
        factor_return_types: Coordinates of the factor returns.
        residual_type: Residual structure for this fit.
        residual_covar_freq: Common grid for residual correlation.
        residual_covar_span: EW span on that grid.
        reg_lambda_freq_dict: Fixed penalties by cadence, if configured.

    Returns:
        Annual covariance components and diagnostics for one information date.

    Raises:
        ValueError: If penalties, residual policy or cluster maps are invalid.
        KeyError: If a required cadence entry is absent.
    """
    if reg_lambda_freq_dict is not None:
        if any(not np.isfinite(value) or value < 0 for value in reg_lambda_freq_dict.values()):
            raise ValueError("cadence penalties must be finite and nonnegative")
        missing = set(asset_returns_dict) - set(reg_lambda_freq_dict)
        if missing:
            raise KeyError(f"no reg_lambda for cadence(s): {sorted(missing)}")
    _validate_residual_type(residual_type)
    provided = [p is not None for p in (precomputed_clusters, precomputed_linkages, precomputed_cutoffs)]
    if any(provided) and not all(provided):
        raise ValueError(
            "precomputed_clusters, precomputed_linkages, and precomputed_cutoffs "
            "must all be provided together, or all be None. Received: "
            f"clusters={'yes' if provided[0] else 'no'}, "
            f"linkages={'yes' if provided[1] else 'no'}, "
            f"cutoffs={'yes' if provided[2] else 'no'}."
        )

    covariance = _factor_covariance(
        risk_factor_prices, estimation_date, x_covar, factor_returns_freq, factor_covar_span,
        is_apply_vol_normalised_returns, factor_return_types,
    )
    fits = _fit_cadences(
        risk_factor_prices, asset_returns_dict, lasso_model,
        factor_return_types=factor_return_types,
        reg_lambda_freq_dict=reg_lambda_freq_dict,
        precomputed_clusters=precomputed_clusters,
        precomputed_linkages=precomputed_linkages,
        precomputed_cutoffs=precomputed_cutoffs,
    )
    return _merge_cadences(
        fits, covariance, lasso_model, assets, estimation_date,
        residual_type, residual_covar_freq, residual_covar_span,
    )


def _factor_covariance(
    prices: pd.DataFrame,
    cutoff: pd.Timestamp,
    supplied: pd.DataFrame | None,
    frequency: str,
    span: int,
    normalise_volatility: bool,
    factor_return_types: dict | None,
) -> pd.DataFrame:
    """Return annual factor covariance in the native factor coordinates.

    Args:
        prices: Factor levels observed through the cutoff.
        cutoff: Sampling endpoint for carrying a recent close.
        supplied: Aligned annual covariance, used as supplied.
        frequency: Sampling cadence of the factor returns.
        span: EW span in factor return observations.
        normalise_volatility: Select the volatility-normalised QIS kernel.
        factor_return_types: Return coordinate of each factor.

    Returns:
        A square factor-by-factor covariance in annual units.
    """
    if supplied is not None:
        return supplied
    covariance = estimate_factor_covariance(
        prices=_covariance_prices_at_cutoff(prices, cutoff),
        returns_freq=frequency,
        demean=True,
        span=span,
        is_apply_vol_normalised_returns=normalise_volatility,
        apply_an_factor=False,
        factor_return_types=factor_return_types,
    )
    covariance *= qis.get_annualisation_conversion_factor(from_freq=frequency, to_freq="YE")
    return covariance


def _fit_cadences(
    risk_factor_prices: pd.DataFrame,
    asset_returns_dict: dict[str, pd.DataFrame],
    lasso_model: LassoModel,
    *,
    factor_return_types: dict | None,
    reg_lambda_freq_dict: dict[str, float] | None,
    precomputed_clusters: dict[str, pd.Series] | None,
    precomputed_linkages: dict[str, np.ndarray] | None,
    precomputed_cutoffs: dict[str, float] | None,
) -> dict[str, _FrequencyFitResult]:
    """Fit the working model in input order on each native return grid.

    Args:
        risk_factor_prices: Factor levels through the cutoff.
        asset_returns_dict: Asset returns grouped by observation cadence.
        lasso_model: Isolated model reused across cadences.
        factor_return_types: Return coordinates for the factors.
        reg_lambda_freq_dict: Optional scalar penalty per cadence.
        precomputed_clusters: Optional membership series per cadence.
        precomputed_linkages: Trees for the supplied memberships.
        precomputed_cutoffs: Cut distances for the supplied trees.

    Returns:
        Loadings, fit statistics, residuals and cluster information by cadence.
        Each fit retains its own observation units before annualisation.

    Raises:
        ValueError: If a supplied cluster map omits a fitted asset.
        KeyError: If the cadence lacks a required configuration entry.
    """
    return {
        freq: _fit_lasso_frequency(
            freq=freq,
            factor_return_types=factor_return_types,
            asset_returns=asset_returns,
            risk_factor_prices=risk_factor_prices,
            lasso_model=lasso_model,
            verbose=False,
            precomputed_clusters=precomputed_clusters,
            precomputed_linkages=precomputed_linkages,
            precomputed_cutoffs=precomputed_cutoffs,
            reg_lambda=None if reg_lambda_freq_dict is None else reg_lambda_freq_dict[freq],
        )
        for freq, asset_returns in asset_returns_dict.items()
    }


def _merge_cadences(
    frequency_results: dict[str, _FrequencyFitResult],
    x_covar: pd.DataFrame,
    lasso_model: LassoModel,
    assets: list[str] | pd.Index | None,
    estimation_date: pd.Timestamp,
    residual_type: str,
    residual_covar_freq: str | None,
    residual_covar_span: float | None,
) -> CurrentFactorCovarData:
    """Annualise fitted components and align the results to the output universe.

    Args:
        frequency_results: Native-cadence fits in input order.
        x_covar: Annual factor covariance in the chosen coordinates.
        lasso_model: Model supplying cadence-specific span metadata.
        assets: Output asset order, including any assets without a fit.
        estimation_date: Information cutoff for the result.
        residual_type: Policy selecting the residual covariance structure.
        residual_covar_freq: Optional common grid for residual correlation.
        residual_covar_span: EW span in common-grid observations.

    Returns:
        A FactorLasso container with annual covariance, variances and intercepts.
        Residuals are scaled by periods per year on their original grids.
        Betas, R-squared and signs retain their fitted units.
    """
    asset_last_betas = []
    last_ewma_vars = []
    last_residual_vars = []
    last_alphas = []
    last_r2 = []
    residuals = []
    residual_metadata = []
    derived_signs_list: list[pd.DataFrame] = []
    for freq, result in frequency_results.items():
        asset_last_betas.append(result.betas)  # (N_freq x M)
        idio_var_scaler = qis.get_annualisation_conversion_factor(from_freq=freq, to_freq="YE")
        last_ewma_vars.append(idio_var_scaler * result.ewma_variances)
        last_residual_vars.append(idio_var_scaler * result.residual_variances)
        last_alphas.append(idio_var_scaler * result.alphas)
        last_r2.append(result.r2)
        residuals.append(idio_var_scaler * result.residuals)
        residual_metadata.append(
            pd.DataFrame(
                {
                    "frequency": freq,
                    "beta_span": _model_for_frequency(lasso_model, freq).span,
                    "annualisation_factor": idio_var_scaler,
                    "residual_scale": idio_var_scaler,
                },
                index=result.betas.index,
            )
        )
        sub = result.derived_signs
        if sub is not None:
            derived_signs_list.append(sub)

    # align to target asset universe
    # betas: concat along axis=0 (rows=assets), reindex rows to target assets, columns to factors
    asset_last_betas = pd.concat(asset_last_betas, axis=0).reindex(columns=x_covar.index).fillna(0.0)
    last_ewma_vars = pd.concat(last_ewma_vars, axis=0).fillna(0.0)
    last_residual_vars = pd.concat(last_residual_vars, axis=0).fillna(0.0)
    last_alphas = pd.concat(last_alphas, axis=0).fillna(0.0)
    last_r2 = pd.concat(last_r2, axis=0).fillna(0.0).clip(0.0, None)
    # Missing signs mean unconstrained coefficients. A zero would impose a hard constraint.
    if derived_signs_list:
        derived_signs = pd.concat(derived_signs_list, axis=0).reindex(columns=x_covar.index)
    else:
        derived_signs = None

    # Prefix cluster and merge labels so each cadence can be recovered after concatenation.
    cluster_series_list = []
    linkage_frames = []
    cutoff_values: dict[str, float] = {}
    for freq, result in frequency_results.items():
        s = result.clusters
        if s is not None:
            cluster_series_list.append(s.astype(str).radd(f"{freq}:"))

        L = result.linkage
        if L is not None:
            linkage_frames.append(
                pd.DataFrame(
                    L,
                    columns=["left", "right", "distance", "n_samples"],
                    index=pd.Index(
                        [f"{freq}:step_{i}" for i in range(L.shape[0])],
                        name="merge_step",
                    ),
                )
            )

        c = result.cutoff
        if c is not None:
            cutoff_values[freq] = float(c)

    clusters_flat: pd.Series | None
    if cluster_series_list:
        clusters_flat = pd.concat(cluster_series_list, axis=0)
        clusters_flat.name = VarianceColumns.CLUSTER.value
    else:
        clusters_flat = None

    linkages_flat: pd.DataFrame | None = pd.concat(linkage_frames, axis=0) if linkage_frames else None

    cutoffs_flat: pd.Series | None = pd.Series(cutoff_values, name="cluster_cutoff") if cutoff_values else None

    # A missing quarterly observation on a monthly grid must remain missing.
    residuals = pd.concat(residuals, axis=1, sort=True)
    if assets is not None:
        asset_last_betas = asset_last_betas.reindex(index=assets).fillna(0.0)
        last_ewma_vars = last_ewma_vars.reindex(index=assets).fillna(0.0)
        last_residual_vars = last_residual_vars.reindex(index=assets).fillna(0.0)
        last_alphas = last_alphas.reindex(index=assets).fillna(0.0)
        last_r2 = last_r2.reindex(index=assets).fillna(0.0)
        if clusters_flat is not None:
            # Reindex cluster assignment to the target asset universe.
            # Missing assets (no fit) get NaN — distinct from any valid cluster ID.
            clusters_flat = clusters_flat.reindex(index=assets)
        if derived_signs is not None:
            derived_signs = derived_signs.reindex(index=assets)
        # Only assets without any fitted history receive zero residuals.
        residuals = residuals.reindex(columns=assets)
        _missing_cols = residuals.columns[residuals.isna().all(axis=0)]
        if len(_missing_cols) > 0:
            residuals.loc[:, _missing_cols] = 0.0

    y_variances = pd.concat(
        [
            last_ewma_vars.rename(VarianceColumns.EWMA_VARIANCE.value),
            last_residual_vars.rename(VarianceColumns.RESIDUAL_VARS.value),
            last_alphas.rename(VarianceColumns.INSAMPLE_ALPHA.value),
            last_r2.rename(VarianceColumns.R2.value),
        ],
        axis=1,
        sort=False,
    )

    cfcd_kwargs = dict(
        x_covar=x_covar,
        y_betas=asset_last_betas,
        y_variances=y_variances,
        clusters=clusters_flat,
        linkages=linkages_flat,
        cutoffs=cutoffs_flat,
        residuals=residuals,
        estimation_date=estimation_date,
    )
    if derived_signs is not None:
        cfcd_kwargs["derived_signs"] = derived_signs
    metadata = pd.concat(residual_metadata).reindex(asset_last_betas.index)
    cfcd_kwargs["residual_metadata"] = metadata
    if residual_type != "orthogonal":
        fitted_correlation = _prepare_residual_correlation(
            residuals,
            metadata,
            last_residual_vars,
            estimation_date,
            residual_covar_freq,
            residual_covar_span,
        )
        cfcd_kwargs["residual_correlation"] = fitted_correlation
    return CurrentFactorCovarData(**cfcd_kwargs)
