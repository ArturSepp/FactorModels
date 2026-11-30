"""Independent synthetic checks of fixed-risk frontier values and paired bands."""

import sys
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_bootstrap_common_horizon import FrontierSolver, center_bootstrap, summarize_paths
import run_bootstrap_common_horizon as frontier_runner


def _two_asset_reference(covariance, mean, targets):
    """Solve the scalar quadratic feasible interval; no optimizer or Cholesky is used."""
    # Portfolio weights are (x, 1-x), with 0 <= x <= 1. This is an independent
    # closed-form verification reference, not an alternative risk API.
    a = covariance[0, 0] + covariance[1, 1] - 2.0 * covariance[0, 1]
    b = 2.0 * (covariance[0, 1] - covariance[1, 1])
    c = covariance[1, 1]
    minimum_weight = np.clip(-b / (2.0 * a), 0.0, 1.0)
    minimum_variance = a * minimum_weight ** 2 + b * minimum_weight + c
    results = []
    for target in np.asarray(targets):
        discriminant = b ** 2 - 4.0 * a * (c - target ** 2)
        assert discriminant >= 0.0
        lower = max(0.0, (-b - np.sqrt(discriminant)) / (2.0 * a))
        upper = min(1.0, (-b + np.sqrt(discriminant)) / (2.0 * a))
        assert lower <= upper
        weight = upper if mean[0] >= mean[1] else lower
        results.append(weight * mean[0] + (1.0 - weight) * mean[1])
    return np.sqrt(minimum_variance), np.asarray(results)


@pytest.mark.parametrize('covariance', [
    np.diag([0.04, 0.01]),
    np.array([[0.09, 0.024], [0.024, 0.04]]),
    np.array([[0.04, 0.012], [0.012, 0.01]]),
])
def test_minimum_variance_matches_bounded_scalar_quadratic(covariance):
    """Cover both an interior minimum and a minimum at a long-only boundary."""
    expected, _ = _two_asset_reference(covariance, np.array([0.08, 0.03]), [0.4])
    actual = FrontierSolver(covariance).minimum_variance_vol()
    assert actual == pytest.approx(expected, abs=2e-7)


@pytest.mark.parametrize('mean', [
    np.array([0.10, 0.02]),
    np.array([0.02, 0.10]),
    np.array([-0.01, -0.07]),
])
def test_two_asset_frontier_matches_analytic_feasible_endpoints(mean):
    """Maximize a linear return over the independent quadratic feasible interval."""
    covariance = np.array([[0.09, 0.024], [0.024, 0.04]])
    targets = np.array([0.193, 0.20, 0.22, 0.26, 0.31])
    _, expected = _two_asset_reference(covariance, mean, targets)
    solver = FrontierSolver(covariance)
    actual = solver.frontier(mean, targets)
    assert np.asarray(actual).shape == targets.shape
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0.0)


def test_nonsymmetric_cholesky_orientation_preserves_true_portfolio_risk():
    """The risk norm must square to Sigma, not to L.T @ L for lower L."""
    covariance = np.array([[0.09, 0.024], [0.024, 0.04]])
    mean = np.array([0.10, 0.02])
    targets = np.array([0.193, 0.205, 0.23, 0.275])
    _, expected = _two_asset_reference(covariance, mean, targets)
    solver = FrontierSolver(covariance)
    actual = solver.frontier(mean, targets)
    weights = np.asarray(solver.last_weights)
    assert weights.shape == (len(targets), 2)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=2e-7, rtol=0.0)
    assert weights.min() >= -2e-7
    assert weights.max() <= 1.0 + 2e-7
    # Direct covariance evaluation is the independent oracle for the norm constraint.
    variance = np.einsum('bi,ij,bj->b', weights, covariance, weights)
    assert np.all(variance <= targets ** 2 + 2e-7)
    np.testing.assert_allclose(variance, targets ** 2, atol=2e-7, rtol=0.0)
    np.testing.assert_allclose(weights @ mean, actual, atol=2e-7, rtol=0.0)
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0.0)


def test_reused_fixed_covariance_solver_updates_both_mean_and_risk_cap():
    """Changing objective parameters cannot leave cached weights from another draw."""
    covariance = np.array([[0.09, 0.024], [0.024, 0.04]])
    solver = FrontierSolver(covariance)
    for mean, targets in [
        (np.array([0.12, 0.04]), np.array([0.205, 0.25, 0.31])),
        (np.array([0.02, 0.11]), np.array([0.193, 0.199, 0.21])),
        (np.array([0.12, 0.04]), np.array([0.205, 0.25, 0.31])),
    ]:
        _, expected = _two_asset_reference(covariance, mean, targets)
        actual = solver.frontier(mean, targets)
        np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0.0)


def test_infeasible_target_raises_without_silently_dropping_a_grid_point():
    """One infeasible target must not become an omitted or NaN frontier result."""
    solver = FrontierSolver(np.diag([0.04, 0.01]))
    with pytest.raises((ValueError, RuntimeError)):
        solver.frontier(np.array([0.08, 0.03]), np.array([0.10, 0.01, 0.15]))


def _synthetic_paths():
    """Twenty-one draws make 5/50/95 percentiles exact order statistics."""
    order = np.array([10, 0, 20, 3, 17, 8, 12, 5, 15, 1, 19, 6, 14, 2, 18, 9, 11, 4, 16, 7, 13])
    levels = np.array([0.03, 0.05, 0.08])
    scales = np.array([1e-4, 2e-4, 3e-4])
    paths = levels + np.square(order[:, None]) * scales
    return paths, levels, scales


def test_identical_paired_paths_have_equal_bands_and_unit_ratio():
    """Summary percentiles agree with independent exact sorted order statistics."""
    paths, levels, scales = _synthetic_paths()
    grid = np.array([0.10, 0.15, 0.20])
    result = summarize_paths({'raw': paths, 'matf': paths.copy()}, grid)
    assert len(result) == len(grid)
    for arm in ['raw', 'matf']:
        for quantile, order in [('p05', 1), ('p50', 10), ('p95', 19)]:
            np.testing.assert_allclose(result[f'{arm}_{quantile}'], levels + order ** 2 * scales,
                                       atol=1e-12, rtol=0.0)
        np.testing.assert_allclose(result[f'{arm}_width'], (19 ** 2 - 1) * scales,
                                   atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(result['ratio'], 1.0, atol=1e-12, rtol=0.0)


def test_width_ratio_uses_matching_targets_and_raw_over_matf_direction():
    """Different contractions at each target expose swapped or shifted ratio inputs."""
    raw, _, _ = _synthetic_paths()
    contraction = np.array([0.25, 0.5, 2.0])
    matf = raw * contraction + np.array([0.02, 0.04, -0.01])
    result = summarize_paths({'raw': raw, 'matf': matf}, np.array([0.1, 0.2, 0.3]))
    np.testing.assert_allclose(result['ratio'], [4.0, 2.0, 0.5], atol=1e-12, rtol=0.0)


@pytest.mark.parametrize('scale', [0.0, 1e-14])
def test_degenerate_matf_bandwidth_is_unavailable_not_infinite_gain(scale):
    """Numerically negligible denominator bands have no interpretable width ratio."""
    raw, _, _ = _synthetic_paths()
    result = summarize_paths({'raw': raw, 'matf': 0.04 + scale * raw},
                             np.array([0.10, 0.15, 0.20]))
    assert np.isnan(result['ratio'].to_numpy()).all()
    assert np.isfinite(result['raw_width'].to_numpy()).all()


def test_zero_raw_width_and_positive_matf_width_has_zero_ratio():
    """A genuine zero numerator is distinct from a degenerate denominator."""
    matf, _, _ = _synthetic_paths()
    result = summarize_paths({'raw': np.full_like(matf, 0.04), 'matf': matf},
                             np.array([0.10, 0.15, 0.20]))
    np.testing.assert_allclose(result['ratio'], 0.0, atol=0.0, rtol=0.0)


@pytest.mark.parametrize('missing', [np.nan, np.inf])
def test_nonfinite_bootstrap_paths_raise_instead_of_silently_reducing_draws(missing):
    """NaN-aware quantiles must not conceal method-specific missing paths."""
    raw, _, _ = _synthetic_paths()
    matf = raw.copy()
    matf[7, 1] = missing
    with pytest.raises((ValueError, RuntimeError)):
        summarize_paths({'raw': raw, 'matf': matf}, np.array([0.10, 0.15, 0.20]))


def test_centering_removes_input_mean_drift_and_preserves_sampling_dispersion():
    """A common-CMA precision comparison removes EWMA resampling drift, not dispersion."""
    full_sample = np.array([0.02, -0.01, 0.04])
    mu0 = np.array([0.04, 0.06, 0.03])
    errors = np.array([[0.0, 0.0, 0.0], [0.02, -0.03, 0.01],
                       [0.04, -0.01, 0.07], [0.02, -0.03, 0.05]])
    means = full_sample + errors
    means_before = means.copy()
    centered = center_bootstrap(means, full_sample, mu0)
    np.testing.assert_allclose(centered.mean(axis=0), mu0, atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(centered - mu0, errors - errors.mean(axis=0),
                               atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(np.diff(centered, axis=0), np.diff(means, axis=0),
                               atol=1e-15, rtol=0.0)
    np.testing.assert_allclose(np.cov(centered, rowvar=False), np.cov(means, rowvar=False),
                               atol=1e-15, rtol=0.0)
    # The original estimate is provenance, not the location of the resampled distribution.
    np.testing.assert_allclose(center_bootstrap(means, full_sample + 0.10, mu0),
                               centered, atol=1e-15, rtol=0.0)
    np.testing.assert_array_equal(means, means_before)


def test_centered_fixed_portfolio_standard_error_matches_gaussian_reference():
    """Monte Carlo mean errors retain the independently known fixed-weight variance."""
    rng = np.random.default_rng(1729)
    full_sample = np.array([0.02, 0.03])
    mu0 = np.array([0.04, 0.06])
    observation_covariance = np.array([[0.09, 0.024], [0.024, 0.04]])
    observation_count = 80
    means = rng.multivariate_normal(full_sample, observation_covariance / observation_count,
                                    size=50_000)
    weights = np.array([0.3, 0.7])
    centered_returns = center_bootstrap(means, full_sample, mu0) @ weights
    empirical = np.std(centered_returns, ddof=1)
    expected_variance = (weights[0] ** 2 * observation_covariance[0, 0]
                         + 2 * weights[0] * weights[1] * observation_covariance[0, 1]
                         + weights[1] ** 2 * observation_covariance[1, 1]) / observation_count
    assert empirical == pytest.approx(np.sqrt(expected_variance), rel=0.015)


@pytest.fixture
def cached_frontier(tmp_path):
    """Small numerical cache with no source return panels or prior images."""
    paths, _, _ = _synthetic_paths()
    grid = np.array([0.10, 0.15, 0.20])
    baseline = np.array([0.04, 0.06, 0.07])
    arms = {name: paths / (i + 1) for i, name in enumerate(frontier_runner.ARMS)}
    table = summarize_paths(arms, grid)
    table['common_baseline'] = baseline
    table.to_csv(tmp_path / 'frontier_bands.csv')
    np.savez(tmp_path / 'frontier_paths.npz', grid=grid, baseline=baseline, **arms)
    manifest = {
        'grid': grid.tolist(), 'draws': len(paths), 'n_obs': 73, 'cash': 0.04,
        'benchmark_vol': 0.15, 'pe_alpha_admission': 0.5,
        'solver_diagnostics': {'failed': 0},
        'code_sha256': {'numerical_generator': 'original-generation-provenance'},
        'output_sha256': {name: sha256((tmp_path / name).read_bytes()).hexdigest()
                          for name in ('frontier_paths.npz', 'frontier_bands.csv')},
    }
    (tmp_path / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return tmp_path, manifest


@pytest.mark.parametrize('defect', ['csv_grid', 'csv_baseline', 'draw_count'])
def test_cached_render_rejects_inconsistent_metadata_even_with_refreshed_hash(cached_frontier, defect):
    """A digest alone cannot certify that reported caps, center and sample size agree."""
    output, manifest = cached_frontier
    if defect == 'draw_count':
        manifest['draws'] += 1
    else:
        import pandas as pd
        table = pd.read_csv(output / 'frontier_bands.csv', index_col=0)
        if defect == 'csv_grid':
            table.index = table.index + 0.001
        else:
            table['common_baseline'] += 0.01
        table.to_csv(output / 'frontier_bands.csv')
        manifest['output_sha256']['frontier_bands.csv'] = sha256(
            (output / 'frontier_bands.csv').read_bytes()).hexdigest()
    (output / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='volatility caps|baseline|draw count'):
        frontier_runner.load_frontier_cache(output)


def test_plot_only_regenerates_missing_images_without_loading_or_estimating(cached_frontier, monkeypatch):
    """Exercise the CLI on real cached paths and preserve all numerical bytes/provenance."""
    output, original = cached_frontier

    def forbidden(*args, **kwargs):
        raise AssertionError('plot-only attempted data loading, estimation or optimization')

    monkeypatch.setattr(frontier_runner, '_load_inputs', forbidden)
    monkeypatch.setattr(frontier_runner, 'estimate_draws', forbidden)
    monkeypatch.setattr(frontier_runner, 'FrontierSolver', forbidden)
    monkeypatch.setattr(sys, 'argv', ['frontier', '--mode', 'plot-only', '--output', str(output)])
    frontier_runner.main()
    current = json.loads((output / 'run_manifest.json').read_text(encoding='utf-8'))
    assert current['code_sha256'] == original['code_sha256']
    for name, digest in original['output_sha256'].items():
        assert sha256((output / name).read_bytes()).hexdigest() == digest
        assert current['output_sha256'][name] == digest
    for name in ('frontier_precision.pdf', 'frontier_precision.png'):
        assert (output / name).stat().st_size > 1000
    assert (output / 'figure_render_receipt.json').exists()
    frontier_runner.verify_artifacts(output)
