"""Quarterly research estimators for the common-horizon frontier experiment.

These estimators condition on the snapshot's already prepared return panels,
factor definitions and forward-looking fundamental inputs. They are not a
reproduction of the model's native-frequency preprocessing.
All means are annual arithmetic approximations, in excess-return space.
"""
from __future__ import annotations

import ast
from concurrent.futures import ProcessPoolExecutor
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

import factorlasso
import qis
from .inputs import mean_adjustment

from .bootstrap_common_horizon import annualized_log_moments


FACTOR_FAMILIES = {
    "Equity": "Equity", "Rates": "Rates", "Credit": "Credit",
    "Credit IG US": "Credit", "Credit HY US": "Credit",
    "Credit IG": "Credit", "Credit HY": "Credit",
    "Credit EM": "Credit", "Carry G10": "Carry", "Carry EM": "Carry", "Carry FX": "Carry",
    "Inflation": "Inflation", "Commodities": "Commodities",
    "Private Equity": "Private Equity", "Rates Vol": "Rates Vol", "Fx": "Fx",
}
FUNDAMENTAL_FACTORS = ("Equity", "Rates", "Credit", "Credit IG US", "Credit HY US", "Credit IG", "Credit HY", "Credit EM")
PRIVATE_FACTOR_ELIGIBLE = ("Private Equity", "Private Credit", "Real Estate")


@dataclass
class EstimatorResult:
    """Canonical-order fitted means, annual covariances and attribution channels."""

    means: dict[str, np.ndarray]
    raw_covar: np.ndarray
    matf_covar: np.ndarray
    betas: np.ndarray
    alpha: np.ndarray
    factor_premia: np.ndarray
    diagnostics: dict[str, Any]
    alpha_log: np.ndarray
    alpha_jensen: np.ndarray
    residual_covar: np.ndarray
    factor_covar: np.ndarray


def _config(manifest: dict) -> dict[str, Any]:
    """Flatten the frozen model configuration rows without changing their values."""
    return {row["Unnamed: 0"]: row["value"]
            for row in manifest["prod_config_snapshot"]}


# qis.compute_ewm uses recursively initialized weights; alpha_const_ uses normalized
# finite-sample geometric weights. This helper reproduces FactorLasso's economic norm.
def economic_weights(n: int, span: float | None) -> np.ndarray:
    """Return the normalized finite-sample weights defining economic residual alpha."""
    if n < 2:
        raise ValueError("at least two observations are required")
    if span is None:
        return np.full(n, 1.0 / n)
    if not np.isfinite(span) or span <= 1:
        raise ValueError("span must exceed one or be None")
    decay = 1.0 - 2.0 / (span + 1.0)
    weights = decay ** np.arange(n - 1, -1, -1)
    return weights / weights.sum()


def weighted_moments(values: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover period log means from the shared arithmetic-moment bridge."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("moments require a complete finite two-dimensional panel")
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (len(values),) or np.any(weights < 0):
        raise ValueError("invalid observation weights")
    if not np.isclose(weights.sum(), 1.0) or np.count_nonzero(weights) < 2:
        raise ValueError("weights must sum to one and contain two positive entries")
    arithmetic, covariance = annualized_log_moments(
        pd.DataFrame(values), annualization_factor=1, weights=weights)
    covar = covariance.to_numpy()
    return arithmetic.to_numpy() - 0.5 * np.diag(covar), covar


def arithmetic_residual_bridge(
        asset_means: np.ndarray, asset_variances: np.ndarray,
        factor_means: np.ndarray, factor_variances: np.ndarray,
        betas: np.ndarray, annualization_factor: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reconcile log regression with arithmetic asset and factor means exactly.

For quarterly log returns, mY=4 E[Y]+2 Var[Y] and mF=4 E[F]+2 Var[F].
Thus alpha_arith = 4(E[Y]-B E[F]) + 2(Var[Y]-B diag Var[F]).
The second term is the complete arithmetic reconciliation, not half residual
variance alone. It includes leverage and cross-factor covariance effects.
"""
    scale = float(annualization_factor)
    raw = scale * asset_means + 0.5 * scale * asset_variances
    factor_arithmetic = scale * factor_means + 0.5 * scale * factor_variances
    alpha_log = scale * (asset_means - np.einsum("ij,ij->i", betas, factor_means))
    alpha_jensen = 0.5 * scale * (
        asset_variances - np.einsum("ij,ij->i", betas, factor_variances))
    return raw, factor_arithmetic, alpha_log, alpha_jensen


class BootstrapEstimators:
    """Refit factor structure and admitted economic alpha on paired quarterly draws."""

    def __init__(self, inputs, baseline_assets: pd.DataFrame,
                 baseline_factors: pd.DataFrame, *, equal_weighted: bool = False,
                 refit_clusters: bool = False, annualization_factor: int = 4):
        """Freeze policies/configuration and establish full-sample reference estimates."""
        self.asset_names = list(baseline_assets.columns)
        self.factor_names = list(baseline_factors.columns)
        self.assets = inputs.assets.loc[self.asset_names].copy()
        self.config = _config(inputs.manifest)
        self.equal_weighted = bool(equal_weighted)
        self.refit_clusters = bool(refit_clusters)
        if annualization_factor not in (4, 12):
            raise ValueError("annualization_factor must be 4 or 12")
        self.annualization_factor = annualization_factor
        self.frequency = "QE" if annualization_factor == 4 else "ME"
        if annualization_factor == 12 and self.assets["frequency"].ne("ME").any():
            raise ValueError("monthly estimator requires only native-monthly assets")
        self.n_obs = len(baseline_assets)
        self.weights = self.assets["w_paper"].to_numpy(dtype=float)
        if np.any((self.weights < 0) | (self.weights > 1)):
            raise ValueError("paper admission weights must lie in [0, 1]")
        self.regional = mean_adjustment(inputs).loc[self.asset_names].to_numpy(dtype=float)
        self.mu0 = (self.assets["factor_excess_cma"]
                    + self.assets["w_paper"] * self.assets["alpha"]).to_numpy(dtype=float)
        factor_premia = inputs.factor_premia
        if isinstance(factor_premia, pd.DataFrame):
            factor_premia = factor_premia["base"]
        self.frozen_premia = factor_premia.loc[self.factor_names].to_numpy(dtype=float)
        self._check_factor_configuration()
        native_spans = ast.literal_eval(self.config["covar_estimation_spec.span_freq_dict"])
        self.spans = {
            ticker: (None if equal_weighted else float(native_spans[self.assets.loc[ticker, "frequency"]])
                     * annualization_factor
                     / (12.0 if self.assets.loc[ticker, "frequency"] == "ME" else 4.0))
            for ticker in self.asset_names}
        self.premium_span = float(self.config["equilibrium_vol.span_months"]) * annualization_factor / 12.0
        self.prior_mean = np.array([
            float(self.config[f"family_sharpe_ratio.{FACTOR_FAMILIES[f]}"])
            for f in self.factor_names])
        self.target_vols = np.array([self._initial_volatility(f) for f in self.factor_names])
        self.carry_components = None
        if "Carry FX" in self.factor_names:
            encoded = inputs.manifest.get("carry_fx_component_returns", {}).get(self.frequency)
            if encoded is None:
                raise ValueError("Carry FX bootstrap requires paired component return inputs")
            self.carry_components = pd.DataFrame.from_dict(encoded, orient="index")
            self.carry_components.index = pd.to_datetime(self.carry_components.index)
            self.carry_components = self.carry_components.reindex(baseline_factors.index)
            if (list(self.carry_components.columns) != ["Carry G10", "Carry EM"]
                    or not np.isfinite(self.carry_components.to_numpy()).all()):
                raise ValueError("Carry FX component returns must align with the common panel")
        self.structural_mask = np.array([
            f not in FUNDAMENTAL_FACTORS and f != "Fx" for f in self.factor_names])
        self.clusters: dict[float | None, pd.Series] = {}
        self._baseline_betas: np.ndarray | None = None
        self.baseline = self.fit(baseline_assets, baseline_factors)
        self._baseline_betas = self.baseline.betas.copy()

    def _check_factor_configuration(self) -> None:
        """Reject unsupported factor/source configurations rather than guessing channels."""
        unknown = set(self.factor_names) - set(FACTOR_FAMILIES)
        if unknown:
            raise ValueError(f"unsupported factors: {sorted(unknown)}")
        if any(f not in ("ME", "QE") for f in self.assets["frequency"]):
            raise ValueError("the quarterly research specification supports ME and QE assets")
        if self.config["covar_estimation_spec.model_type"] != "FACTOR_CLUSTER_GROUP_LASSO":
            raise ValueError("snapshot does not declare the supported FCGL research specification")
        if self.config["equilibrium_vol.return_freq"] != "ME":
            raise ValueError("premium calibration frequency requires an explicit conversion")
        if self.config["equilibrium_vol.use_log_returns"] != "True":
            raise ValueError("premium calibration must use the documented log-return convention")

    def _initial_volatility(self, factor: str) -> float:
        """Use the explicit pricing seed when construction has no volatility target."""
        value = self.config.get(f"factor_vol.{factor}")
        if value is not None and str(value) not in ("None", "nan"):
            return float(value)
        basket = str(self.config.get(f"basket.{factor}", ""))
        for field in basket.split("|"):
            if field.strip().startswith("initial_volatility="):
                return float(field.strip().split("=", 1)[1])
        raise ValueError(f"Missing volatility initialization for {factor}")

    @property
    def spec_dict(self) -> dict[str, Any]:
        """Describe every material conditional input and estimator convention."""
        return {
            "specification": "common-horizon research fit conditional on frozen preprocessing",
            "n_observations": self.n_obs, "asset_order": self.asset_names,
            "annualization_factor": self.annualization_factor, "frequency": self.frequency,
            "factor_order": self.factor_names, "equal_weighted": self.equal_weighted,
            "beta_alpha_spans_periods": self.spans,
            "premium_vol_span_periods": self.premium_span,
            "premium_vol_rule": "qis EWMA squared log returns, initialized from target variance",
            "carry_fx_premium_rule": ("50/50 component Sharpe-times-volatility premia; paired component returns resampled with asset/factor observations"
                                      if self.carry_components is not None else None),
            "factor_sharpe_assumptions": dict(zip(self.factor_names, self.prior_mean.tolist())),
            "fixed_fundamental_factors": [f for f in self.factor_names if f in FUNDAMENTAL_FACTORS],
            "fx_risk_only": True, "regional_addons_fixed": True,
            "admission_weights": dict(zip(self.asset_names, self.weights.tolist())),
            "refit_clusters": self.refit_clusters,
            "clusters_by_span": {str(k): v.to_dict() for k, v in self.clusters.items()},
            "loadings": "refitted by fresh factorlasso FCGL per span group per draw",
            "signs": "declared basket signs and metadata private-factor gate; other signs auto-derived",
            "apply_ols_prior": self.config.get("covar_estimation_spec.apply_ols_prior", "False") == "True",
            "prior_selection_type": self.config.get("covar_estimation_spec.prior_selection_type", "highest_r2"),
            "named_set_max_vif": self._beta_prior_options(self.asset_names).get("named_set_max_vif"),
            "named_set_policy_source": ("recorded_snapshot" if
                "covar_estimation_spec.named_set_max_vif" in self.config else
                "pre_1_0_4_snapshot_joint_prior_geometry"),
            "pe_beta_prior": self.config.get("covar_estimation_spec.pe_beta_prior"),
            "prior_bounds": self._prior_bound_options(),
            "dm_ig_beta_prior": self.config.get("beta_prior_policy.dm_ig_beta_prior"),
            "dm_ig_prior_other_factors": self.config.get("beta_prior_policy.dm_ig_prior_other_factors"),
            "factor_for_prior": (self._worksheet_prior_selection(self.asset_names).dropna().to_dict()
                                 if self._prior_selection_policy() == "worksheet_factor_columns"
                                 else self._resolved_prior_selection(self.asset_names).dropna().to_dict()
                                 if self._prior_selection_policy() == "resolved_metadata"
                                 else self.assets["factor_for_prior"].dropna().to_dict()
                                 if self._prior_selection_policy() == "metadata_map" else {}),
            "automatic_beta_priors": "joint selected-factor OLS re-estimated per draw; unmapped highest-R2; nonzero prior signs override detected signs subject to hard gates",
            "mean_bridge": "s*weighted_log_mean + 0.5*s*unbiased_weighted_log_variance",
            "alpha_bridge": "s*economic_log_intercept + 0.5*s*(asset_variance-B*factor_variances)",
            "raw_mean_weights": "matched to each asset's factor-fit weights",
            "raw_uniform": "separate full-history equally weighted direct-mean reference",
            "joint_risk": "annualized common-period sample factor covariance plus diagonal weighted residual variance",
        }

    def _panels(self, assets: pd.DataFrame, factors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Validate paired data and replace repeated source labels with ordered quarter labels."""
        if list(assets.columns) != self.asset_names or list(factors.columns) != self.factor_names:
            raise ValueError("asset/factor columns must have their canonical order")
        if len(assets) != self.n_obs or not assets.index.equals(factors.index):
            raise ValueError("draw panels must preserve paired observations and sample size")
        if not np.isfinite(assets.to_numpy()).all() or not np.isfinite(factors.to_numpy()).all():
            raise ValueError("draw panels must be complete and finite")
        index = pd.date_range("2000-03-31", periods=len(assets), freq=self.frequency)
        return (pd.DataFrame(assets.to_numpy(copy=True), index=index, columns=self.asset_names),
                pd.DataFrame(factors.to_numpy(copy=True), index=index, columns=self.factor_names))

    def _explicit_signs(self, tickers: list[str]) -> pd.DataFrame:
        """Read declared basket signs and retain the snapshot's private-factor eligibility gate."""
        signs = pd.DataFrame(np.nan, index=tickers, columns=self.factor_names)
        metadata_flags = "pe_factor_exposure" in self.assets.columns
        if metadata_flags:
            eligible = self._asset_flags(tickers, "pe_factor_exposure")
            long_only = self._asset_flags(tickers, "long_only_betas") | eligible
        for factor in self.factor_names:
            basket = str(self.config.get(f"basket.{factor}", ""))
            if "sign=+1.0" in basket:
                signs.loc[long_only if metadata_flags else slice(None), factor] = 1.0
            elif "sign=-1.0" in basket:
                signs.loc[long_only if metadata_flags else slice(None), factor] = -1.0
            if "gated" in basket:
                excluded = (~eligible if metadata_flags
                            else ~self.assets.loc[tickers, "sleeve"].isin(PRIVATE_FACTOR_ELIGIBLE))
                signs.loc[excluded, factor] = 0.0
                if metadata_flags:
                    signs.loc[eligible, factor] = 1.0
        for column in ("ExcludedFactor1", "ExcludedFactor2", "ExcludedFactor3"):
            if column in self.assets:
                for ticker, factor in self.assets.loc[tickers, column].dropna().items():
                    if factor not in self.factor_names:
                        raise ValueError(f"Unknown excluded factor {factor!r} for {ticker}")
                    signs.loc[ticker, factor] = 0.0
        return signs

    def _asset_flags(self, tickers: list[str], name: str) -> pd.Series:
        """Read explicit frozen instrument flags without treating the string False as true."""
        if name not in self.assets:
            raise ValueError(f"snapshot requires instrument metadata {name!r}")
        flags = self.assets.loc[tickers, name].map(
            {True: True, False: False, "True": True, "False": False,
             "true": True, "false": False, "1": True, "0": False})
        if flags.isna().any():
            raise ValueError(f"snapshot instrument metadata {name!r} must be boolean")
        return flags.astype(bool)

    def _worksheet_prior_selection(self, tickers: list[str]) -> pd.Series:
        """Read the frozen labels; FactorLasso re-estimates joint OLS within every draw."""
        columns = ["FactorPrior1", "FactorPrior2"]
        if not set(columns) <= set(self.assets.columns):
            raise ValueError("snapshot requires FactorPrior1 and FactorPrior2")
        selected = {}
        for ticker, row in self.assets.loc[tickers, columns].iterrows():
            names = [str(v).strip() for v in row if pd.notna(v) and str(v).strip()]
            if len(names) != len(set(names)) or not set(names) <= set(self.factor_names):
                raise ValueError(f"invalid worksheet prior selection for {ticker}: {names}")
            if names:
                selected[ticker] = names[0] if len(names) == 1 else tuple(names)
        return pd.Series(selected, dtype=object).reindex(tickers)

    def _resolved_prior_selection(self, tickers: list[str]) -> pd.Series:
        """Decode current recorded mapper labels while leaving unclassified assets automatic."""
        selected = self.assets.loc[tickers, "factor_for_prior"].astype(object).copy()
        for ticker, value in selected.dropna().items():
            names = str(value).split(" + ")
            if len(set(names)) != len(names) or not set(names) <= set(self.factor_names):
                raise ValueError(f"invalid recorded prior selection for {ticker}: {value}")
            selected.at[ticker] = names[0] if len(names) == 1 else tuple(names)
        return selected

    def _prior_selection_policy(self) -> str | None:
        """Resolve explicit paper policies or the recorded selector version of the model."""
        policy = self.config.get("beta_prior_policy.factor_for_prior")
        if policy is not None:
            return policy
        version = self.config.get("run.expert_prior_map_version")
        if version == "workbook-selectors-v1":
            if "factor_for_prior" not in self.assets:
                raise ValueError("the recorded selector policy requires resolved priors")
            return "resolved_metadata"
        if version is not None:
            raise ValueError(f"unsupported prior mapper version: {version}")
        return None

    def _beta_prior_options(self, tickers: list[str]) -> dict[str, Any]:
        """Pass the FactorLasso priors only when the snapshot explicitly declares that policy."""
        if "covar_estimation_spec.apply_ols_prior" not in self.config:
            return {}
        options = {
            "apply_ols_prior": self.config["covar_estimation_spec.apply_ols_prior"] == "True",
            "prior_selection_type": self.config.get("covar_estimation_spec.prior_selection_type", "highest_r2"),
        }
        # These frozen refit specifications predate FL 1.0.4's default VIF guard.
        # Preserve their declared joint OLS prior; honour a newer explicit policy.
        vif = self.config.get("covar_estimation_spec.named_set_max_vif")
        options["named_set_max_vif"] = (None if vif is None or str(vif) in
                                         ("None", "nan") else float(vif))
        policy = self._prior_selection_policy()
        if policy is not None:
            if "beta_prior_policy.dm_ig_beta_prior" in self.config:
                raise ValueError("fixed IG prior and selected OLS policy are incompatible")
            if policy == "worksheet_factor_columns":
                options["factor_for_prior"] = self._worksheet_prior_selection(tickers)
            elif policy == "resolved_metadata":
                options["factor_for_prior"] = self._resolved_prior_selection(tickers)
            elif policy == "metadata_map":
                options["factor_for_prior"] = self.assets.loc[tickers, "factor_for_prior"].copy()
            else:
                raise ValueError("unsupported factor_for_prior policy")
        matrix = None
        ig_value = self.config.get("beta_prior_policy.dm_ig_beta_prior")
        if ig_value is not None:
            ig_prior = float(ig_value)
            if not np.isfinite(ig_prior) or ig_prior < 0:
                raise ValueError("DM IG beta prior must be finite and nonnegative")
            other_prior = float(self.config.get("beta_prior_policy.dm_ig_prior_other_factors", 0.0))
            if other_prior != 0.0:
                raise ValueError("DM IG policy requires zero targets on other factors")
            eligible = self._asset_flags(tickers, "dm_ig_prior_eligible")
            if eligible.any() and "Credit IG US" not in self.factor_names:
                raise ValueError("DM IG-designated assets require a Credit IG US factor")
            matrix = pd.DataFrame(np.nan, index=tickers, columns=self.factor_names)
            # Finite zeros replace the automatic winner as well as its other
            # target cells; these are penalty centres, not loading constraints.
            matrix.loc[eligible, :] = 0.0
            if "Credit IG US" in self.factor_names:
                matrix.loc[eligible, "Credit IG US"] = ig_prior
        value = self.config.get("covar_estimation_spec.pe_beta_prior", "None")
        if value is not None and str(value) != "None":
            prior = float(value)
            if not np.isfinite(prior) or prior < 0:
                raise ValueError("PE beta prior must be finite and nonnegative")
            eligible = self._asset_flags(tickers, "pe_factor_exposure")
            if eligible.any() and "Private Equity" not in self.factor_names:
                raise ValueError("PE-designated assets require a Private Equity factor")
            # the model's beta-prior policy, applied from the frozen snapshot without a
            # dependency on a private package.
            if matrix is None:
                matrix = pd.DataFrame(np.nan, index=tickers, columns=self.factor_names)
            if "Private Equity" in self.factor_names:
                matrix.loc[eligible, "Private Equity"] = prior
        if matrix is not None:
            options["factors_beta_prior"] = matrix
        return options

    def _prior_bound_options(self) -> dict[str, Any]:
        """Use native FactorLasso bounds with HAC lags for the actual resampled cadence.

        Monthly assets on a quarterly grid use the declared quarterly bandwidth,
        just as their EWMA span is expressed in quarters. Archived snapshots that
        predate native bounds keep those bounds disabled.
        """
        value = self.config.get("covar_estimation_spec.expert_prior_bound_n_std")
        if value is None or str(value) in ("None", "nan"):
            return {}
        lag_map = self.config.get("covar_estimation_spec.expert_prior_hac_lags_freq_dict")
        if lag_map is None or str(lag_map) in ("None", "nan"):
            lags = int(self.config.get("covar_estimation_spec.expert_prior_hac_lags", 0))
        else:
            mapping = ast.literal_eval(lag_map) if isinstance(lag_map, str) else lag_map
            lags = int(mapping[self.frequency])
        return {"expert_prior_bound_n_std": float(value), "expert_prior_hac_lags": lags}

    def _cadence_penalty(self, tickers: list[str]) -> tuple[float, str | None]:
        """Express the frozen native penalty in the resampled return-period units.

        The normalized residual second moment scales with period length. Holding
        the annualized loss/penalty trade-off fixed therefore multiplies a native
        monthly penalty by 12/4 on the common quarterly grid. No sample-length
        conversion is applied. Legacy snapshots retain their recorded scalar.
        """
        value = self.config.get("covar_estimation_spec.reg_lambda_freq_dict")
        if value is None or str(value) in ("None", "nan"):
            return float(self.config["covar_estimation_spec.reg_lambda"]), None
        mapping = ast.literal_eval(value) if isinstance(value, str) else value
        frequencies = self.assets.loc[tickers, "frequency"].unique()
        if len(frequencies) != 1:
            raise ValueError("cadence-penalty fit group must have one native frequency")
        native = frequencies[0]
        native_scale = 12 if native == "ME" else 4
        return float(mapping[native]) * native_scale / self.annualization_factor, native

    def _loss_and_sign_options(self) -> dict[str, Any]:
        """Read the frozen objective/sign policy; missing fields preserve legacy behavior."""
        mode = self.config.get("covar_estimation_spec.loss_normalization", "sample")
        options = {}
        if hasattr(factorlasso.LassoModel, "loss_normalization"):
            options["loss_normalization"] = mode
        elif mode != "sample":
            raise RuntimeError("normalized snapshot requires updated FactorLasso")
        if hasattr(factorlasso.LassoModel, "auto_sign_use_fit_span"):
            options["auto_sign_use_fit_span"] = str(self.config.get(
                "covar_estimation_spec.auto_sign_use_fit_span", "False")) == "True"
            options["auto_sign_variance"] = self.config.get(
                "covar_estimation_spec.auto_sign_variance", "independent")
        release = self.config.get("covar_estimation_spec.auto_sign_excluded_factors")
        if release is not None and str(release) not in ("None", "nan"):
            options["auto_sign_excluded_factors"] = ast.literal_eval(release) if isinstance(release, str) else release
        return options

    def _fit_group(self, y: pd.DataFrame, x: pd.DataFrame, span: float | None):
        """Use the FactorLasso API for one jointly penalized asset group on its configured span."""
        native_warmup = int(self.config.get("covar_estimation_spec.warmup_period", 12))
        warmup = max(int(np.ceil(native_warmup * self.annualization_factor
                                / (12 if self.assets.loc[t, "frequency"] == "ME" else 4)))
                     for t in y.columns)
        penalty, native = self._cadence_penalty(list(y.columns))
        cluster_key = (span, native) if native is not None else span
        model = factorlasso.LassoModel(
            model_type=factorlasso.LassoModelType.FACTOR_CLUSTER_GROUP_LASSO,
            reg_lambda=penalty,
            **self._loss_and_sign_options(),
            **self._prior_bound_options(),
            span=span, cutoff_fraction=float(self.config["covar_estimation_spec.cluster_cutoff_fraction"]),
            linkage_method=self.config["covar_estimation_spec.linkage_method"],
            distance_transform=self.config["covar_estimation_spec.distance_transform"],
            dependence_measure=self.config["covar_estimation_spec.dependence_measure"],
            gerber_threshold=float(self.config["covar_estimation_spec.gerber_threshold"]),
            l1_weight=float(self.config["covar_estimation_spec.l1_weight"]),
            demean=True, solver=self.config["covar_estimation_spec.solver"],
            warmup_period=warmup,
            factors_beta_loading_signs=self._explicit_signs(list(y.columns)),
            auto_sign_constraints=self.config["covar_estimation_spec.auto_sign_constraints"] == "True",
            auto_sign_threshold_t=float(self.config["covar_estimation_spec.auto_sign_threshold_t"]),
            auto_sign_adaptive_weights=self.config["covar_estimation_spec.auto_sign_adaptive_weights"] == "True",
            auto_sign_adaptive_floor=float(self.config["covar_estimation_spec.auto_sign_adaptive_floor"]),
            **self._beta_prior_options(list(y.columns)),
        )
        external = None if self.refit_clusters else self.clusters.get(cluster_key)
        model.fit(x=x, y=y, external_clusters=external)
        if not np.isfinite(model.coef_.to_numpy()).all():
            raise RuntimeError("factorlasso returned non-finite loadings")
        if cluster_key not in self.clusters:
            self.clusters[cluster_key] = model.clusters_.copy()
        return model

    def fit(self, asset_returns: pd.DataFrame, factor_returns: pd.DataFrame, *,
            fixed_loadings: bool = False, prior_shock: np.ndarray | None = None) -> EstimatorResult:
        """Estimate every comparator from the same paired draw with the same mean weights."""
        component_draw = (None if self.carry_components is None
                          else self.carry_components.loc[factor_returns.index].to_numpy())
        y, x = self._panels(asset_returns, factor_returns)
        scale = self.annualization_factor
        yv, xv = y.to_numpy(), x.to_numpy()
        n_assets, n_factors = len(self.asset_names), len(self.factor_names)
        betas = np.empty((n_assets, n_factors))
        alpha_log_owner = np.empty(n_assets)
        means_y, vars_y = np.empty(n_assets), np.empty(n_assets)
        means_f, vars_f = np.empty_like(betas), np.empty_like(betas)
        residual_vars = np.empty(n_assets)
        group_diagnostics = {}
        if fixed_loadings and self._baseline_betas is None:
            raise ValueError("fixed loadings require an established baseline")
        cadence_map = self.config.get("covar_estimation_spec.reg_lambda_freq_dict")
        separate_cadences = cadence_map is not None and str(cadence_map) not in ("None", "nan")
        groups = {ticker: (self.spans[ticker], self.assets.loc[ticker, "frequency"]
                          if separate_cadences else None) for ticker in self.asset_names}
        for group in dict.fromkeys(groups.values()):
            span, native = group
            pos = np.array([i for i, ticker in enumerate(self.asset_names) if groups[ticker] == group])
            tickers = [self.asset_names[i] for i in pos]
            weights = economic_weights(len(y), span)
            ym, yc = weighted_moments(yv[:, pos], weights)
            fm, fc = weighted_moments(xv, weights)
            if fixed_loadings:
                b = self._baseline_betas[pos]
                owner_alpha = ym - b @ fm
            else:
                model = self._fit_group(y.loc[:, tickers], x, span)
                b = model.coef_.to_numpy()
                owner_alpha = model.alpha_const_.to_numpy()
            independent_alpha = weights @ (yv[:, pos] - xv @ b.T)
            if not np.allclose(owner_alpha, independent_alpha, atol=2e-12, rtol=1e-10):
                raise AssertionError("FactorLasso economic alpha disagrees with original-unit residual mean")
            betas[pos] = b
            alpha_log_owner[pos] = scale * owner_alpha
            means_y[pos], vars_y[pos] = ym, np.diag(yc)
            means_f[pos], vars_f[pos] = fm, np.diag(fc)
            _, rc = weighted_moments(yv[:, pos] - xv @ b.T, weights)
            residual_vars[pos] = scale * np.diag(rc)
            group_diagnostics[str(group) if separate_cadences else str(span)] = {"n_assets": len(pos), "span_periods": span,
                                           "refitted": not fixed_loadings}
        raw, historical_factor, alpha_log, alpha_jensen = arithmetic_residual_bridge(
            means_y, vars_y, means_f, vars_f, betas, annualization_factor=scale)
        if not np.allclose(alpha_log, alpha_log_owner, atol=2e-12, rtol=1e-10):
            raise AssertionError("arithmetic bridge changed economic log alpha")
        alpha = alpha_log + alpha_jensen
        systematic_historical = np.einsum("ij,ij->i", betas, historical_factor)
        historical_full = systematic_historical + alpha
        if not np.allclose(historical_full, raw, atol=2e-12, rtol=1e-10):
            raise AssertionError("historical factor/full-alpha mean identity failed")
        # Premium calibration is an EWMA second-moment rule, distinct from covariance
        # volatility. The public qis function preserves target-seeded initialization.
        premium_vols = np.asarray(qis.compute_ewm_vol(
            xv, span=self.premium_span, mean_adj_type=qis.MeanAdjType.NONE,
            init_value=self.target_vols ** 2 / scale, annualization_factor=scale))[-1]
        sharpe = self.prior_mean.copy()
        if prior_shock is not None:
            shock = np.asarray(prior_shock, dtype=float)
            if shock.shape != sharpe.shape or not np.isfinite(shock).all():
                raise ValueError("prior shock must be a finite canonical factor vector")
            if np.any(shock[~self.structural_mask] != 0):
                raise ValueError("prior shocks apply only to structural-premium channels")
            sharpe += shock
        premia = self.frozen_premia.copy()
        premia[self.structural_mask] = (sharpe * premium_vols)[self.structural_mask]
        if component_draw is not None:
            component_vols = np.asarray(qis.compute_ewm_vol(
                component_draw, span=self.premium_span, mean_adj_type=qis.MeanAdjType.NONE,
                init_value=np.full(2, 0.05 ** 2 / scale), annualization_factor=scale))[-1]
            carry_index = self.factor_names.index("Carry FX")
            premia[carry_index] = sharpe[carry_index] * float(np.mean(component_vols))
        if "Fx" in self.factor_names:
            premia[self.factor_names.index("Fx")] = 0.0
        systematic = betas @ premia + self.regional
        uniform_y, uniform_covar = weighted_moments(yv, economic_weights(len(y), None))
        _, factor_covar = weighted_moments(xv, economic_weights(len(x), None))
        _, residual_covar = weighted_moments(yv - xv @ betas.T, economic_weights(len(y), None))
        factor_covar = scale * factor_covar
        # factorlasso estimates beta; its rolling covariance exporter assumes a native
        # rolling path. This is the declared one-draw quarterly factor-risk identity.
        matf_covar = betas @ factor_covar @ betas.T + np.diag(residual_vars)
        means = {
            "raw": raw, "historical_full": historical_full,
            "historical_admitted": systematic_historical + self.weights * alpha,
            "matf": systematic + self.weights * alpha,
            "factor_only": systematic,
            "raw_uniform": scale * uniform_y + 0.5 * scale * np.diag(uniform_covar),
        }
        return EstimatorResult(
            means=means, raw_covar=scale * uniform_covar, matf_covar=matf_covar,
            betas=betas, alpha=alpha, factor_premia=premia,
            alpha_log=alpha_log, alpha_jensen=alpha_jensen,
            residual_covar=scale * residual_covar, factor_covar=factor_covar,
            diagnostics={"groups": group_diagnostics, "premium_vols": premium_vols.tolist(),
                         "historical_identity_max_abs": float(np.max(np.abs(historical_full - raw))),
                         "owner_alpha_max_abs": float(np.max(np.abs(alpha_log - alpha_log_owner))),
                         "prior_shock": prior_shock is not None},
        )


_WORKER_ESTIMATOR = None
_WORKER_PANEL = None


def _fit_initializer(panel, estimator):
    """Share the exact validated sample and baseline with spawned workers."""
    global _WORKER_ESTIMATOR, _WORKER_PANEL
    _WORKER_PANEL = panel
    _WORKER_ESTIMATOR = estimator


def _gls_cache_payload(result):
    """Persist GLS inputs additively without changing historical fitted arrays."""
    factor_component = result.betas @ result.factor_covar @ result.betas.T
    return {"means": result.means, "betas": result.betas, "alpha": result.alpha,
            "raw_covar": result.raw_covar, "matf_covar": result.matf_covar,
            "factor_covariance": result.factor_covar,
            "residual_variances": np.diag(result.matf_covar-factor_component),
            "admitted_alpha": result.means["matf"]-result.means["factor_only"],
            "solver_success": True}


def _fit_draw(indices):
    result = _WORKER_ESTIMATOR.fit(_WORKER_PANEL.assets.iloc[indices],
                                    _WORKER_PANEL.factors.iloc[indices])
    return _gls_cache_payload(result)


def estimate_draws(panel, estimator, args, output):
    """Refit the four estimators on each paired index column and persist the audit arrays."""
    from .bootstrap_common_horizon import paired_bootstrap_indices
    indices = paired_bootstrap_indices(panel, num_samples=args.draws,
                                       block_size=args.block, seed=args.seed)
    means = {name: [] for name in estimator.baseline.means}
    stored = {name: [] for name in ("betas", "alpha", "raw_covar", "matf_covar",
                                   "factor_covariance", "residual_variances",
                                   "admitted_alpha", "solver_success")}
    start = time.monotonic()
    if args.workers > 1:
        pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_fit_initializer,
                                   initargs=(panel, estimator))
        iterator = pool.map(_fit_draw, indices.T, chunksize=4)
    else:
        pool = None
        def serial_results():
            for index in indices.T:
                fit = estimator.fit(panel.assets.iloc[index], panel.factors.iloc[index])
                yield _gls_cache_payload(fit)
        iterator = serial_results()
    try:
        for draw, result in enumerate(iterator, start=1):
            for name in means:
                means[name].append(np.asarray(result["means"][name]))
            for name in stored:
                stored[name].append(np.asarray(result[name]))
            if draw % 250 == 0 or draw == args.draws:
                print(f"Refitted draws: {draw}/{args.draws}; elapsed {time.monotonic()-start:.1f}s",
                      flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    arrays = {f"means_{name}": np.stack(values) for name, values in means.items()}
    arrays.update({name: np.stack(values) for name, values in stored.items()})
    arrays["indices"] = indices
    arrays.update({f"baseline_{name}": np.asarray(value)
                   for name, value in estimator.baseline.means.items()})
    baseline = _gls_cache_payload(estimator.baseline)
    arrays.update({f"baseline_{name}": np.asarray(baseline[name])
                   for name in ("betas", "residual_variances", "factor_covariance",
                                "admitted_alpha")})
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("estimation produced non-finite output")
    arrays["asset_names"] = np.asarray(panel.assets.columns, dtype=str)
    arrays["factor_names"] = np.asarray(panel.factors.columns, dtype=str)
    arrays["gls_cache_schema"] = np.asarray("paired-estimator-gls-v1")
    np.savez_compressed(output / "estimator_draws.npz", **arrays)
    return arrays
