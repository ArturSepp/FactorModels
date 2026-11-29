"""Labelled results for monthly fund benchmark comparison and realised attribution.

Purpose: Keep full-sample estimates and opening-exposure attribution traceable to their samples.
Inputs: Completed fits, realised monthly returns and FM's prepared provenance.
Outputs: Benchmark diagnostics, dated exposures and contribution tables with their calendar ledgers.
Units: Summary alpha and its limits are arithmetic annual decimals. Covariances use monthly intercept units.
Conditioning: Pointwise normal intervals condition on each prespecified unpenalised regression.
Ownership: FM owns these plain tables so report renderers can consume them without an estimator dependency.
"""
from dataclasses import dataclass

import pandas as pd

__all__ = ["TrackRecordComparison", "TrackRecordAttribution"]


@dataclass(frozen=True, eq=False)
class TrackRecordComparison:
    """Retain static fits and their exact source and sample information.

    The summary's annual residual volatility uses residual degrees of freedom.
    Coefficients are indexed by benchmark and factor, and retain source columns,
    input units and vintages. Each covariance has axes (term, factor), starting
    with ('intercept', '') and followed by ('beta', factor) in model order.
    Fitted excess returns are monthly decimals on the requested calendar.
    Excluded months and unidentified fits have missing predictions.

    Args:
        share_class: Fund identifier used in the comparison.
        currency: Reporting currency.
        fee_basis: Gross, net or undisclosed.
        min_months: Minimum common observations required per fit.
        alpha_confidence_level: Pointwise interval coverage, expressed as a fraction.
        summary: Annual alpha, uncertainty, fit diagnostics and sample counts by benchmark.
        coefficients: Factor slopes, HAC standard errors and input provenance.
        hac_covariances: Labelled monthly-intercept and slope covariance matrix per model.
        fitted_excess_returns: Monthly fitted decimal returns on the full reporting grid.
        sample: Common inclusion flag and exclusion reasons by month.
        return_definitions: Fund and cash economic definitions, sources, units and vintages.
    """

    share_class: str
    currency: str
    fee_basis: str
    min_months: int
    alpha_confidence_level: float
    summary: pd.DataFrame
    coefficients: pd.DataFrame
    hac_covariances: dict[str, pd.DataFrame]
    fitted_excess_returns: pd.DataFrame
    sample: pd.DataFrame
    return_definitions: pd.DataFrame


@dataclass(frozen=True, eq=False)
class TrackRecordAttribution:
    """Realised attribution using exposures selected at the prior month-end decision.

    Monthly returns and contributions are decimal, opening betas are dimensionless.
    The ledger records fit and release timestamps, fit age in days at the decision,
    estimation and realised-data status, and the static comparison's sample mask.
    The annual unexplained mean is twelve times its eligible-month arithmetic mean.

    Args:
        benchmark: Designated attribution model, if supplied.
        share_class: Fund identifier.
        currency: Reporting currency.
        fee_basis: Gross, net or undisclosed.
        estimator: Trailing OLS or the supplied estimator name.
        source: Provenance of the training data or supplied exposures.
        fit_window: Description of the estimation window and minimum history.
        availability_convention: Release or reconstruction rule used at each opening.
        monthly: Fund, cash, excess, explained and unexplained monthly returns.
        opening_betas: Dimensionless factor exposures selected before each realised month.
        contributions: Monthly decimal returns attributed to the individual factors.
        ledger: Decision, fit and release dates, coverage and exclusion reasons.
    """

    benchmark: str | None
    share_class: str
    currency: str
    fee_basis: str
    estimator: str
    source: str
    fit_window: str
    availability_convention: str
    monthly: pd.DataFrame
    opening_betas: pd.DataFrame
    contributions: pd.DataFrame
    ledger: pd.DataFrame

    @property
    def covered_months(self) -> int:
        """Count months with both an opening fit and complete realised data."""
        return int(self.ledger["eligible"].sum())

    @property
    def annualised_unexplained_mean(self) -> float:
        """Annual arithmetic unexplained return, including intercept and noise."""
        return float(12 * self.monthly["unexplained_excess"].mean())
