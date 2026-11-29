"""Canonical factor-model, GLS and CMA numerical API."""

from factormodels.utils.version import __version__

from factormodels.gls_diagnostic import (
    GlsGeometry,
    GlsPremiaResult,
    GlsResolutionResult,
    GlsUncertaintyScenario,
    GlsLoadingStabilityResult,
    ResidualOpportunity,
    compute_gls_geometry,
    compute_gls_resolution,
    compute_gls_uncertainty,
    compute_gls_reference_uncertainty,
    compute_gls_adviser_disagreement,
    compute_gls_provider_contrast,
    compute_gls_loading_stability,
    compute_gls_loading_stability_contrast,
    summarize_gls_loading_stability,
    compute_residual_opportunity,
    infer_factor_premia,
    factor_mimicking_portfolios,
    gls_projector,
    gls_split,
    CompletionResult,
    CompletionStatus,
    achievable_sharpe2,
    ceiling_premium_correlation_split,
    completion_sharpe2,
    factor_ceiling,
    fixed_exposure_fpir,
    fpir,
    holdings_decomposition,
    hurdle_premia,
    ir_bound,
    overlay_value,
    partial_overlay_value,
    tangency_access_split,
)

from factormodels.gls_diagnostic import (
    annual_arithmetic_from_log,
    AdmissionPolicy,
    CmaDiagnosticInputs,
    CmaDiagnosticResult,
    CmaDiagnosticSpec,
    compute_cma_diagnostics,
    without_admitted_alpha,
    CmaIdentificationResult,
    compute_cma_identification,
    CmaConditionalGlsResult,
    compute_conditional_gls_intervals,
)

from factormodels.estimation import (
    FactorCovarEstimator,
)

from factormodels.analytics.models import (
    DatedFactorCovariance,
    FactorModelSnapshot,
    RollingFactorModel,
    PreparedSnapshotDiagnostics,
)

from factormodels.estimation._results import (
    snapshots_from_factorlasso, snapshot_from_moments,
    estimate_historical_alpha, prepare_snapshot_diagnostics,
)
from factormodels.estimation.composition import compose_snapshots
from factormodels.estimation.residual_variants import prepare_residual_variant
from factormodels.analytics.model_payloads import model_to_payload, model_from_payload
from factormodels.analytics.model_archives import write_model_archive, read_model_archive

from factormodels.analytics.risk import (
    build_risk_model,
)

from factormodels.analytics.definitions import (
    DEFAULT_VOL_WARMUP_PERIOD,
    RiskFactors,
    FactorFamily,
    VolTargetPolicy,
    Factor,
    FactorModelSpec,
    assemble_factor_model,
    normalise_factor_labels,
)

from factormodels.analytics.construction import (
    DEFAULT_RETURNS_FREQ,
    build_factor_panel,
    build_factor_catalogue_panel,
    select_factor_prices,
    compute_factor_nav,
    compute_risk_factor_portfolio,
    compute_live_strategic_weights,
    compute_volatility_targeted_portfolio,
)

from factormodels.analytics.beta_constraints import (
    compute_beta_loading_signs,
)
from factormodels.analytics._track_record_inputs import (
    MonthlyReturns, SnapshotHistory, PreparedTrackRecord, french_benchmarks, prepare_track_record_inputs,
)
from factormodels.analytics._track_record_results import TrackRecordComparison, TrackRecordAttribution
from factormodels.estimation._track_record_comparison import fit_track_record_benchmarks
from factormodels.estimation._track_record_attribution import attribute_track_record
from factormodels.reports._track_record_factsheet import render_track_record_factsheet

from factormodels.gls_diagnostic import (
    FactorOpportunityModel,
    alpha_dispersion,
    factor_access_metrics,
    candidate_access_gain,
    portfolio_opportunity_metrics,
    alpha_uncertainty_metrics,
    removal_uncertainty,
    fixed_portfolio_alpha_interval,
    subset_dispersion,
    dispersion_concentration,
    removal_diagnostics,
    bundle_removal_diagnostics,
    compare_universe_dispersion,
    sample_universe_dispersion,
)
from factormodels.analytics.portfolio_context import prepare_portfolio_context
from factormodels.estimation.cluster_scores import (
    extract_rolling_clusters, prepare_cluster_scores, prepare_cluster_labels,
)
from factormodels.estimation.cluster_lineage import prepare_cluster_lineage, prepare_cluster_fingerprints
from factormodels.utils import (
    get_paths, get_resource_path, get_output_path,
    resolve_resource_path, resolve_output_path, create_output_directory,
)

from factormodels.estimation.equity_fx import (
    EquityFxRiskSpec, EquityFxRiskSnapshot, build_currency_exposure, augment_equity_fx_model,
)


from factormodels.estimation.equity_payoff import (
    EquityPayoffRiskSpec, EquityPayoffRiskSnapshot, build_funded_currency_exposure,
    compute_payoff_factor_returns, assemble_equity_payoff_risk,
)


__all__ = [
    "MonthlyReturns", "SnapshotHistory", "PreparedTrackRecord", "TrackRecordComparison", "TrackRecordAttribution",
    "french_benchmarks", "prepare_track_record_inputs", "fit_track_record_benchmarks", "attribute_track_record",
    "render_track_record_factsheet",
    "EquityPayoffRiskSpec", "EquityPayoffRiskSnapshot", "build_funded_currency_exposure",
    "compute_payoff_factor_returns", "assemble_equity_payoff_risk",
    'EquityFxRiskSpec', 'EquityFxRiskSnapshot', 'build_currency_exposure', 'augment_equity_fx_model',
    "PreparedSnapshotDiagnostics",
    "snapshots_from_factorlasso",
    "snapshot_from_moments",
    "estimate_historical_alpha",
    "prepare_snapshot_diagnostics",
    "compose_snapshots",
    "prepare_residual_variant",
    "model_to_payload",
    "model_from_payload",
    "write_model_archive",
    "read_model_archive",
    "get_paths",
    "resolve_resource_path",
    "resolve_output_path",
    "create_output_directory",
    "get_resource_path",
    "get_output_path",
    "FactorOpportunityModel",
    "alpha_dispersion",
    "factor_access_metrics",
    "candidate_access_gain",
    "portfolio_opportunity_metrics",
    "alpha_uncertainty_metrics",
    "removal_uncertainty",
    "fixed_portfolio_alpha_interval",
    "subset_dispersion",
    "dispersion_concentration",
    "removal_diagnostics",
    "bundle_removal_diagnostics",
    "compare_universe_dispersion",
    "sample_universe_dispersion",
    "prepare_portfolio_context",
    "extract_rolling_clusters",
    "prepare_cluster_scores",
    "prepare_cluster_labels",
    "prepare_cluster_lineage",
    "prepare_cluster_fingerprints",

    "GlsGeometry",
    "GlsPremiaResult",
    "GlsResolutionResult",
    "GlsUncertaintyScenario",
    "GlsLoadingStabilityResult",
    "ResidualOpportunity",
    "compute_gls_geometry",
    "compute_gls_resolution",
    "compute_gls_uncertainty",
    "compute_gls_reference_uncertainty",
    "compute_gls_adviser_disagreement",
    "compute_gls_provider_contrast",
    "compute_gls_loading_stability",
    "compute_gls_loading_stability_contrast",
    "summarize_gls_loading_stability",
    "compute_residual_opportunity",
    "infer_factor_premia",
    "factor_mimicking_portfolios",
    "gls_projector",
    "gls_split",
    "CompletionResult",
    "CompletionStatus",
    "achievable_sharpe2",
    "ceiling_premium_correlation_split",
    "completion_sharpe2",
    "factor_ceiling",
    "fixed_exposure_fpir",
    "fpir",
    "holdings_decomposition",
    "hurdle_premia",
    "ir_bound",
    "overlay_value",
    "partial_overlay_value",
    "tangency_access_split",
    "AdmissionPolicy",
    "CmaDiagnosticInputs",
    "CmaDiagnosticResult",
    "CmaDiagnosticSpec",
    "annual_arithmetic_from_log",
    "compute_cma_diagnostics",
    "without_admitted_alpha",
    "CmaIdentificationResult",
    "compute_cma_identification",
    "CmaConditionalGlsResult",
    "compute_conditional_gls_intervals",
    "FactorCovarEstimator",
    "DatedFactorCovariance",
    "FactorModelSnapshot",
    "RollingFactorModel",
    "build_risk_model",
    "DEFAULT_VOL_WARMUP_PERIOD",
    "RiskFactors",
    "FactorFamily",
    "VolTargetPolicy",
    "Factor",
    "FactorModelSpec",
    "assemble_factor_model",
    "normalise_factor_labels",
    "DEFAULT_RETURNS_FREQ",
    "build_factor_panel",
    "build_factor_catalogue_panel",
    "select_factor_prices",
    "compute_factor_nav",
    "compute_risk_factor_portfolio",
    "compute_live_strategic_weights",
    "compute_volatility_targeted_portfolio",
    "compute_beta_loading_signs",
]
