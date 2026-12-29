"""Current and rolling factor-model estimation from supplied market histories.
Purpose: Fit complete current and rolling factor models from supplied historical data.
Inputs: FL configuration, factor prices, per-cadence asset returns, cutoff and residual policy.
Outputs: FactorCovarEstimator.fit_current and fit_rolling return completed FM contracts.
Units: Asset observations are declared log returns or single-cadence SIMPLE payoffs; moments are annualised by
    native cadence.
Conditioning: Truncate all histories at each cutoff, isolate fitting state and preserve the selected residual
    covariance.
Ownership: FM orchestrates and owns completed results; FL fits loadings/residuals and QIS estimates factor covariance.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
import qis
from factorlasso import CurrentFactorCovarData, LassoModel, LassoModelType, ResidualVarianceEstimator

from factormodels.estimation._clustering import _current_cluster_inputs, _rolling_cluster_paths
from factormodels.estimation._pipeline import _fit_at_cutoff
from factormodels.estimation._results import _materialize
from factormodels.estimation._residuals import _residual_policy, _reuse_residual_correlation
from factormodels.analytics.models import (
    DatedFactorCovariance,
    FactorModelSnapshot,
    RollingFactorModel,
    _return_types,
)


__all__ = ["FactorCovarEstimator"]


@dataclass(frozen=True)
class FactorCovarEstimator:
    """Configure a complete current/rolling factor fit without mutating supplied models.

    Factor covariance uses QIS sampling/EWMA; loadings, priors, signs, clustering
    and residual statistics use FactorLasso. Every fit returns a completed FM
    model, including its selected asset covariance. Configuration is separate
    from fitted state; use dataclasses.replace to construct another configuration.

    Args:
        lasso_model: FL configuration, copied without fitted state for each call.
        factor_returns_freq: Factor-covariance sampling cadence, separate from the
            regression cadences in asset_returns_dict.
        factor_covar_span: EWMA span in factor return observations.
        rebalancing_freq: Calendar cadence for rolling output snapshots.
        is_apply_vol_normalised_returns: Select the QIS normalized-return kernel.
        include_factors_in_clustering: Use factor references for HCGL/FCGL partitions.
        factor_clustering_freqs: Selected response cadences for those references.
        residual_type: orthogonal, empirical, shrinkage, exposure_cluster or residual_cluster.
        residual_covar_freq: Common residual grid; None selects the slowest cadence.
        residual_covar_span: EWMA span on the common residual grid.
        residual_corr_weight: Correlation retention for empirical and cluster targets.
        residual_shrinkage: Fraction moved to the diagonal for shrinkage, default 0.5.
        residual_var_weight: Multiplier on the complete selected residual block.
        residual_variance_estimator: FactorLasso residual policy. The default
            centred corrects only for a fitted mean. This overrides the copied
            model's policy while retaining its edf_draws and edf_seed.
        reg_lambda_freq_dict: Optional fixed regression penalty per response cadence.
        factor_return_types: Exact factor coordinate map; None means LOG.
        factor_groups: Optional provider-neutral QIS factor groups.
        asset_return_type: Log returns by default; simple_payoff accepts prepared arithmetic
            increments on one common cadence without NAV construction or log conversion.

    QIS centres ordinary factor covariance at the cutoff. The volatility-normalised
    kernel operates on observed returns. In the centred estimate, a factor's row
    and column stay zero until its second return on the covariance grid. A supplied
    covariance retains its values. On each regression grid, loadings stay zero
    until the factor has at least max(2, warmup_period) returns. A warmup_period
    of None requires two returns. Each cutoff uses only the history to that date.
    If no factor is active, ridge fits only an intercept for the residual
    variance. Once a factor is active, the configured demeaning applies. Asset return
    observations are supplied in the declared coordinate. SIMPLE payoff fitting is restricted
    to one common factor/response/residual cadence; it does not compound signed payoffs.
    """

    lasso_model: LassoModel
    factor_returns_freq: str = "W-WED"
    factor_covar_span: int = 52
    rebalancing_freq: str = "QE"
    is_apply_vol_normalised_returns: bool = False
    include_factors_in_clustering: bool = False
    factor_clustering_freqs: list[str] | None = None
    residual_type: str = "orthogonal"
    residual_covar_freq: str | None = None
    residual_covar_span: float | None = None
    residual_corr_weight: float = 1.0
    residual_var_weight: float = 1.0
    reg_lambda_freq_dict: dict[str, float] | None = None
    factor_return_types: dict | None = None
    factor_groups: dict | None = None
    asset_return_type: Literal["log", "simple_payoff"] = "log"
    residual_shrinkage: float | None = None
    residual_variance_estimator: str = "centred"

    def __post_init__(self) -> None:
        """Validate configuration before a numerical fit is attempted."""
        if not isinstance(self.lasso_model, LassoModel):
            raise TypeError("lasso_model must be a FactorLasso LassoModel configuration")
        if not isinstance(self.residual_variance_estimator, str) or self.residual_variance_estimator not in tuple(
            ResidualVarianceEstimator
        ):
            choices = ", ".join(item.value for item in ResidualVarianceEstimator)
            raise ValueError(f"residual_variance_estimator must be one of {choices}")
        if not np.isfinite(self.residual_var_weight) or self.residual_var_weight < 0:
            raise ValueError("residual_var_weight must be finite and nonnegative")
        if self.asset_return_type not in ("log", "simple_payoff"):
            raise ValueError("asset_return_type must be log or simple_payoff")
        if self.asset_return_type == "simple_payoff" and self.residual_covar_freq not in (
            None,
            self.factor_returns_freq,
        ):
            raise ValueError("SIMPLE payoff residuals must use the factor cadence")
        self._fit_residual_type()
        if not isinstance(self.include_factors_in_clustering, bool):
            raise TypeError("include_factors_in_clustering must be a bool")
        if self.factor_clustering_freqs is not None and (
            not isinstance(self.factor_clustering_freqs, (list, tuple))
            or not self.factor_clustering_freqs
            or not all(isinstance(freq, str) and freq for freq in self.factor_clustering_freqs)
        ):
            raise ValueError("factor_clustering_freqs must be a non-empty sequence of frequency names")
        if self.include_factors_in_clustering and self.lasso_model.model_type not in (
            LassoModelType.HIERARCHICAL_CLUSTER_GROUP_LASSO,
            LassoModelType.FACTOR_CLUSTER_GROUP_LASSO,
        ):
            raise ValueError("factor clustering references require HCGL or FCGL")

    def _working_model(self) -> LassoModel:
        """Copy the full regression configuration and select the snapshot residual policy."""
        params = deepcopy(self.lasso_model.get_params())
        params["residual_variance_estimator"] = self.residual_variance_estimator
        return LassoModel(**params)

    def _fit_residual_type(self) -> str:
        """Select the residual history required for the configured assembly policy."""
        kind, retention, _ = _residual_policy(self.residual_type, self.residual_corr_weight, self.residual_shrinkage)
        if kind == "shrinkage" and (retention == 0. or self.residual_var_weight == 0.):
            return "orthogonal"  # No correlation history is required at the diagonal endpoint.
        return kind

    def _use_factor_references(self, freq: str) -> bool:
        """Return whether this response cadence includes factors when clustering."""
        return self.include_factors_in_clustering and (
            self.factor_clustering_freqs is None or freq in self.factor_clustering_freqs
        )

    def _fit_history(
        self,
        factors: pd.DataFrame,
        returns: dict[str, pd.DataFrame],
        model: LassoModel,
        cutoff: pd.Timestamp,
        assets: list[str] | pd.Index | None,
        *,
        covariance: pd.DataFrame | None = None,
        clusters: dict | None = None,
        linkages: dict | None = None,
        cutoffs: dict | None = None,
    ) -> CurrentFactorCovarData:
        """Supply one cutoff's observed panels and settings to the annual covariance fit."""
        return _fit_at_cutoff(
            factors, returns, model,
            estimation_date=cutoff,
            assets=assets,
            x_covar=covariance,
            factor_returns_freq=self.factor_returns_freq,
            factor_covar_span=self.factor_covar_span,
            is_apply_vol_normalised_returns=self.is_apply_vol_normalised_returns,
            precomputed_clusters=clusters,
            precomputed_linkages=linkages,
            precomputed_cutoffs=cutoffs,
            factor_return_types=deepcopy(self.factor_return_types),
            residual_type=self._fit_residual_type(),
            residual_covar_freq=self.residual_covar_freq,
            residual_covar_span=self.residual_covar_span,
            reg_lambda_freq_dict=deepcopy(self.reg_lambda_freq_dict),
        )

    def _inputs(
        self,
        risk_factor_prices: pd.DataFrame,
        asset_returns_dict: Mapping[str, pd.DataFrame],
        cutoff: str | date | datetime | np.datetime64 | pd.Timestamp,
    ) -> tuple[pd.Timestamp, pd.DataFrame, dict[str, pd.DataFrame]]:
        """Truncate every historical panel and validate the asset partition."""
        cutoff = pd.Timestamp(cutoff)
        if pd.isna(cutoff):
            raise ValueError("cutoff must be a valid date")

        def history(panel: pd.DataFrame, name: str) -> pd.DataFrame:
            """Validate labels and return an owned history ending at the requested cutoff."""
            if not isinstance(panel, pd.DataFrame) or panel.empty:
                raise ValueError(f"{name} must be a nonempty DataFrame")
            if (
                not isinstance(panel.index, pd.DatetimeIndex)
                or panel.index.hasnans
                or not panel.index.is_unique
                or not panel.index.is_monotonic_increasing
            ):
                raise ValueError(f"{name} requires an ordered unique DatetimeIndex")
            if not panel.columns.is_unique:
                raise ValueError(f"{name} columns must be unique")
            result = panel.loc[:cutoff].copy()
            if result.empty:
                raise ValueError(f"{name} has no observations at cutoff")
            return result

        factors = history(risk_factor_prices, "risk_factor_prices")
        if not asset_returns_dict:
            raise ValueError("asset_returns_dict must contain at least one cadence")
        returns = {
            freq: history(panel, f"returns[{freq}]") for freq, panel in asset_returns_dict.items()
        }
        if self.asset_return_type == "simple_payoff" and set(returns) != {self.factor_returns_freq}:
            raise ValueError("SIMPLE payoffs require one common factor/response cadence")
        labels = [asset for panel in returns.values() for asset in panel.columns]
        if len(set(labels)) != len(labels):
            raise ValueError("assets must belong to exactly one return cadence")
        return cutoff, factors, returns

    def _snapshot(
        self, data: CurrentFactorCovarData, cutoff: pd.Timestamp, provenance: Mapping[str, Any]
    ) -> FactorModelSnapshot:
        """Attach selected assembly policy and coordinate metadata to a fitted result."""
        estimated = provenance["factor_covariance"] == "estimated"
        provenance = {
            **provenance,
            "factor_returns_freq": self.factor_returns_freq if estimated else None,
            "factor_covar_span": self.factor_covar_span if estimated else None,
            "factor_covariance_units": "annual_native_coordinates",
            "variance_convention": "ew_reference",
            "residual_variance_estimator": ResidualVarianceEstimator(self.residual_variance_estimator).value,
            "factor_covariance_demean": (not self.is_apply_vol_normalised_returns) if estimated else None,
            "factor_covariance_vol_normalised": (self.is_apply_vol_normalised_returns if estimated else None),
            "asset_return_type": self.asset_return_type,
            "reg_lambda": self.lasso_model.reg_lambda,
            "reg_lambda_freq_dict": deepcopy(self.reg_lambda_freq_dict),
        }
        return _materialize(
            data=data,
            cutoff=cutoff,
            residual_type=self.residual_type,
            residual_var_weight=self.residual_var_weight,
            residual_corr_weight=self.residual_corr_weight,
            residual_shrinkage=self.residual_shrinkage,
            factor_return_types=self.factor_return_types,
            factor_groups=self.factor_groups,
            provenance=provenance,
        )

    def fit_current(
        self,
        risk_factor_prices: pd.DataFrame,
        asset_returns_dict: dict[str, pd.DataFrame],
        *,
        cutoff: pd.Timestamp,
        assets: list[str] | pd.Index | None = None,
        factor_covariance: DatedFactorCovariance | None = None,
        precomputed_clusters: dict | None = None,
        precomputed_linkages: dict | None = None,
        precomputed_cutoffs: dict | None = None,
        precomputed_asof: pd.Timestamp | None = None,
    ) -> FactorModelSnapshot:
        """Fit one completed model using only information available through cutoff.

        A supplied covariance must declare observation and availability dates.
        External clustering maps require precomputed_asof and all three maps;
        this date declares when the assignments were available. Priors/signs in
        lasso_model are caller-selected information that must also be known by
        cutoff. Input indices declare availability; FM cannot infer publication
        delays or restatements absent from the supplied data.

        Args:
            risk_factor_prices: Ordered date-by-factor prices or native levels through
                cutoff, excluding later rows. Only the covariance estimate uses the last
                close as the cutoff price when it is one to four calendar days old.
            asset_returns_dict: Date-by-asset panels keyed by cadence. Each asset belongs
                to one panel. Values follow the configured asset_return_type.
            cutoff: Information date limiting every input history.
            assets: Optional ordered output assets; unavailable fits have zero loadings
                and variance statistics, so callers must enforce investment eligibility.
            factor_covariance: Optional annual native-coordinate covariance with declared
                observation and availability dates. None estimates it from factor history.
            precomputed_clusters: Optional external cluster memberships by cadence.
            precomputed_linkages: Linkages accompanying the cluster memberships.
            precomputed_cutoffs: Cluster cut distances accompanying the memberships.
            precomputed_asof: Availability date required for all external clustering maps.

        Returns:
            FactorModelSnapshot: Owned loadings, selected annual covariance, fit statistics
            and provenance. factor_observation_date is the last available input price row;
            the covariance cadence may use an earlier sampled return.

        Raises:
            ValueError: If labels or histories are invalid, no input observations exist at
                or before cutoff, or supplied covariance/clustering is unavailable at cutoff.
            TypeError: If factor_covariance is not a DatedFactorCovariance.
        """
        cutoff, factors, returns = self._inputs(risk_factor_prices, asset_returns_dict, cutoff)
        return_types = _return_types(factors.columns, self.factor_return_types)
        covariance = None
        provenance = {
            "factor_observation_date": factors.index[-1],
            "asset_observation_dates": {freq: panel.index[-1] for freq, panel in returns.items()},
            "factor_covariance": "estimated",
        }
        if factor_covariance is not None:
            if not isinstance(factor_covariance, DatedFactorCovariance):
                raise TypeError("factor_covariance must be DatedFactorCovariance")
            covariance = factor_covariance.at_cutoff(cutoff, factors.columns, return_types)
            provenance.update(
                factor_covariance="supplied",
                covariance_observation_date=factor_covariance.observation_date,
                covariance_available_date=factor_covariance.available_date,
            )
        if any(value is not None for value in (precomputed_clusters, precomputed_linkages, precomputed_cutoffs)):
            if precomputed_asof is None or pd.isna(pd.Timestamp(precomputed_asof)):
                raise ValueError("external clustering requires precomputed_asof")
            if pd.Timestamp(precomputed_asof) > cutoff:
                raise ValueError("external clustering is not available at cutoff")
            provenance["clustering_available_date"] = pd.Timestamp(precomputed_asof)
        model = self._working_model()
        _, clusters, linkages, cutoffs = _current_cluster_inputs(
            factors, returns, model, cutoff, self.rebalancing_freq,
            self.include_factors_in_clustering, self._use_factor_references,
            deepcopy(self.factor_return_types),
            deepcopy(precomputed_clusters), deepcopy(precomputed_linkages), deepcopy(precomputed_cutoffs),
        )
        data = self._fit_history(
            factors, returns, model, cutoff, assets,
            covariance=covariance, clusters=clusters, linkages=linkages, cutoffs=cutoffs,
        )
        return self._snapshot(data, cutoff, provenance)

    def fit_rolling(
        self,
        risk_factor_prices: pd.DataFrame,
        asset_returns_dict: dict[str, pd.DataFrame],
        *,
        time_period: qis.TimePeriod,
        assets: list[str] | pd.Index | None = None,
        rebalancing_freq: str | None = None,
    ) -> RollingFactorModel:
        """Fit completed expanding-history models on the selected calendar schedule.

        Each snapshot is causal at its own date. Cluster smoothing is prepared by
        FactorLasso on the same causal schedule; complete common-period residual
        correlation may be held between slower residual observations.

        Args:
            risk_factor_prices: Ordered date-by-factor prices or native levels, including
                earlier history for warm-up. At each cutoff, only the covariance estimate
                carries the last close forward by one to four calendar days.
            asset_returns_dict: Return panels keyed by cadence, with disjoint asset columns
                and values in the configured asset return convention.
            time_period: Requested output interval; each fit uses information through its
                own date, with no observations after time_period.end.
            assets: Optional ordered output universe; callers enforce asset eligibility.
            rebalancing_freq: Override of the configured rolling output cadence.

        Returns:
            RollingFactorModel: Completed snapshots keyed by their information cutoff.

        Raises:
            ValueError: If histories, labels, policy or cadence configuration are invalid.
        """
        _, factors, returns = self._inputs(risk_factor_prices, asset_returns_dict, time_period.end)
        _return_types(factors.columns, self.factor_return_types)
        model = self._working_model()
        frequency = rebalancing_freq or self.rebalancing_freq
        schedule = qis.generate_dates_schedule(
            time_period=time_period, freq=frequency, include_start_date=False, include_end_date=False
        )
        paths = _rolling_cluster_paths(
            factors, returns, model, schedule, frequency,
            self.include_factors_in_clustering, self._use_factor_references, deepcopy(self.factor_return_types),
        )

        snapshots = {}
        previous_residual = None
        for scheduled_date in schedule:
            cutoff, prices, panels = self._inputs(factors, returns, scheduled_date)
            for freq, panel in panels.items():
                if model.warmup_period is not None and len(panel) < model.warmup_period:
                    raise ValueError(
                        f"too early time_period.start={time_period.start} "
                        f"for return {returns[freq].index}: increase start"
                    )
            data = self._fit_history(
                prices, panels, model, cutoff, assets,
                clusters=None if paths is None else {freq: path.clusters[cutoff] for freq, path in paths.items()},
                linkages=None if paths is None else {freq: path.linkages[cutoff] for freq, path in paths.items()},
                cutoffs=None if paths is None else {freq: path.cutoffs[cutoff] for freq, path in paths.items()},
            )
            if self._fit_residual_type() != "orthogonal":
                data, previous_residual = _reuse_residual_correlation(data, previous_residual)
            snapshots[cutoff] = self._snapshot(
                data, cutoff,
                {
                    "factor_observation_date": prices.index[-1],
                    "asset_observation_dates": {freq: panel.index[-1] for freq, panel in panels.items()},
                    "factor_covariance": "estimated",
                },
            )
        return RollingFactorModel(snapshots)
