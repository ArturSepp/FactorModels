"""Independent numerical contracts for completed current/rolling estimation."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import qis

from factormodels.estimation.tests._fixtures import estimator, panels


def test_factor_covariance_sampling_and_annualisation_match_explicit_weights():
    """Check sampling, mean removal and annual units without the QIS covariance kernel."""
    factors, returns = panels()
    fitted = estimator().fit_current(factors, returns, cutoff=factors.index[-1])
    sampled = factors.resample("ME").last()
    log_returns = np.log(sampled).diff().iloc[1:]
    decay = 1. - 2. / 37.
    weights = decay ** np.arange(len(log_returns) - 1, -1, -1)
    weights /= weights.sum()
    changes = log_returns.to_numpy()
    deviations = changes - weights @ changes
    reference = 12. * np.einsum("t,ti,tj->ij", weights, deviations, deviations) / (1. - weights @ weights)
    np.testing.assert_allclose(fitted.factor_covariance, reference, rtol=1e-12, atol=1e-14)


def test_completed_covariance_matches_independent_factor_pair_sum():
    """Rebuild every covariance entry independently of FL assembly."""
    factors, returns = panels()
    fitted = estimator(residual_var_weight=.35).fit_current(
        factors, returns, cutoff=factors.index[-1])
    beta, factor = fitted.loadings, fitted.factor_covariance
    residual = fitted.residual_covariance
    reference = np.empty((len(beta), len(beta)))
    for i, a in enumerate(beta.index):
        for j, b in enumerate(beta.index):
            reference[i, j] = sum(
                beta.at[a, k] * factor.at[k, ell] * beta.at[b, ell]
                for k in beta.columns for ell in beta.columns
            ) + residual.at[a, b]
    np.testing.assert_allclose(fitted.asset_covariance, reference, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(
        np.diag(residual), .35 * fitted.fit_statistics.residual_var, rtol=1e-14)
    assert fitted.residual_metadata.frequency.to_dict() == {"a": "ME", "b": "ME", "c": "QE"}
    assert fitted.residual_metadata.annualisation_factor.to_dict() == {"a": 12., "b": 12., "c": 4.}


def test_empirical_result_owns_selected_full_residual_risk():
    """Reconstruct selected correlated covariance directly from prepared correlation."""
    factors, returns = panels()
    fitted = estimator(residual_type="empirical", residual_corr_weight=.6).fit_current(
        factors, returns, cutoff=factors.index[-1])
    variances = fitted.fit_statistics.residual_var.to_numpy()
    corr = fitted.residual_correlation.to_numpy()
    reference = .6 * corr * np.sqrt(variances[:, None] * variances[None, :])
    np.fill_diagonal(reference, variances)
    np.testing.assert_allclose(fitted.residual_covariance, reference, rtol=1e-13, atol=1e-15)
    assert np.any(np.abs(reference - np.diag(variances)) > 1e-7)
    beta, factor = fitted.loadings.to_numpy(), fitted.factor_covariance.to_numpy()
    np.testing.assert_allclose(fitted.asset_covariance, beta @ factor @ beta.T + reference)


@pytest.mark.parametrize("policy", ["orthogonal", "empirical"])
def test_current_and_rolling_results_have_the_same_explicit_date_contract(policy):
    """Current B/F/diagonals agree; rolling empirical correlation is held between updates."""
    factors, returns = panels()
    configured = estimator(residual_type=policy)
    period = qis.TimePeriod("2022-06-30", "2022-12-31")
    rolling = configured.fit_rolling(factors, returns, time_period=period)
    assert len(rolling.snapshots) > 1
    for date, snapshot in rolling.snapshots.items():
        current = configured.fit_current(factors, returns, cutoff=date)
        pd.testing.assert_frame_equal(snapshot.loadings, current.loadings)
        pd.testing.assert_frame_equal(snapshot.factor_covariance, current.factor_covariance)
        np.testing.assert_allclose(np.diag(snapshot.asset_covariance), np.diag(current.asset_covariance))
        if policy == "orthogonal" or snapshot.residual_correlation_metadata['estimation_date'] == date:
            pd.testing.assert_frame_equal(snapshot.asset_covariance, current.asset_covariance)
        else:
            assert snapshot.residual_correlation_metadata['estimation_date'] < date
            assert snapshot.residual_correlation_metadata['observation_date'] <= date
        assert snapshot.cutoff == date
    assert len(rolling.snapshots) == len(rolling.covariances)


def test_fits_do_not_mutate_model_configuration_or_previous_result():
    """Fitted state belongs to each completed result, not the supplied FL config."""
    factors, returns = panels()
    configured = estimator()
    assert configured.lasso_model.estimated_betas is None
    first = configured.fit_current(factors, returns, cutoff=factors.index[-12])
    expected = first.loadings.copy()
    second = configured.fit_current(factors, returns, cutoff=factors.index[-1])
    assert configured.lasso_model.estimated_betas is None
    pd.testing.assert_frame_equal(first.loadings, expected)
    assert first is not second
    changed = replace(configured, residual_var_weight=0.)
    factor_only = changed.fit_current(factors, returns, cutoff=factors.index[-12])
    np.testing.assert_allclose(factor_only.residual_covariance, 0.)
