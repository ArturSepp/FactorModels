"""Independent checks of common centering, paired paths and policy band arithmetic."""
import numpy as np
import pytest

from matf.policy_precision import center_bootstrap, summarize_paths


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


def test_plot_policy_uses_two_panels_and_current_optima(tmp_path, monkeypatch):
    """Exercise the licensed chart using synthetic paths and a public Matplotlib backend."""
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure
    from matf.policy_precision import MANDATES, _plot_policy

    grid = np.array([.04, .07, .10, .16, .05, .08, .11, .13])
    paths = np.arange(21)[:, None] * .001 + grid[None, :] * .3
    table = summarize_paths({"raw": paths, "matf": paths / 2}, grid)
    table["benchmark_vol"] = grid
    table["common_baseline"] = grid * .4
    table.index = MANDATES
    figures = []
    save = Figure.savefig

    def capture(fig, *args, **kwargs):
        figures.append(fig)
        return save(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    try:
        _plot_policy(table, .04, tmp_path)
        assert (tmp_path / "frontier_precision.pdf").read_bytes().startswith(b"%PDF")
        fig, = figures
        assert len(fig.axes) == 2
        assert [t.get_text() for t in fig.legends[0].get_texts()] == [
            "Median, without alternatives", "Median, with alternatives",
            "Current CMA optimum, without alternatives", "Current CMA optimum, with alternatives"]
        for ax in fig.axes:
            assert [line.get_marker() for line in ax.lines[:2]] == ["o", "s"]
            optima = [c for c in ax.collections if c.get_label() == "Current CMA optimum"]
            assert len(optima) == 2
            for marks in optima:
                xy = marks.get_offsets()
                np.testing.assert_allclose(xy[:, 1], xy[:, 0] * .4 + .04, rtol=0, atol=1e-15)
    finally:
        plt.close("all")
