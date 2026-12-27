"""Group the public entry points for building and using a factor model.

Purpose: Identify the core subset of the package root by workflow.
Inputs: Public names as strings.
Outputs: CORE_API maps each workflow to an ordered tuple of names.
Units: Names and workflow labels are dimensionless.
Conditioning: The inventory is static and independent of fitted data.
Ownership: This module groups names. The package root defines the public exports.
"""

__all__ = ["CORE_API"]

CORE_API: dict[str, tuple[str, ...]] = {
    "Factor definitions and construction": (
        "Factor",
        "FactorFamily",
        "VolTargetPolicy",
        "RiskFactors",
        "FactorModelSpec",
        "assemble_factor_model",
        "build_factor_panel",
        "compute_beta_loading_signs",
    ),
    "Estimation": (
        "FactorCovarEstimator",
        "DatedFactorCovariance",
    ),
    "Fitted model": (
        "FactorModelSnapshot",
        "RollingFactorModel",
        "snapshot_from_moments",
        "prepare_snapshot_diagnostics",
        "estimate_historical_alpha",
        "build_risk_model",
        "write_model_archive",
        "read_model_archive",
    ),
    "Factor premia and CMA audit": (
        "infer_factor_premia",
        "annual_arithmetic_from_log",
        "CmaDiagnosticInputs",
        "compute_cma_diagnostics",
    ),
}
