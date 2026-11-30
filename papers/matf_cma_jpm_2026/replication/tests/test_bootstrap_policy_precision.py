"""Independent two-asset references for the benchmark-relative bootstrap solver."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_bootstrap_policy_precision import PolicySolver


@pytest.mark.parametrize("means, direction", [
    (np.array([0.10, 0.02]), 1),
    (np.array([0.02, 0.10]), -1),
])
def test_tracking_error_boundary_matches_analytic_two_asset_optimum(means, direction):
    """The optimal active first-asset weight is TE divided by pairwise risk."""
    covariance = np.diag([0.04, 0.01])
    benchmark = np.array([[0.4, 0.6]])
    solver = PolicySolver(covariance, benchmark)
    values = solver.solve(means)
    first = 0.4 + direction * 0.015 / np.sqrt(0.04 + 0.01)
    expected_weights = np.array([first, 1 - first])
    np.testing.assert_allclose(solver.last_weights[0], expected_weights, atol=2e-6, rtol=0)
    assert values[0] == pytest.approx(float(means @ expected_weights), abs=2e-7)


def test_relative_box_binds_and_zero_benchmark_asset_cannot_enter():
    """The 50% band is relative to benchmark weights, including a zero sleeve."""
    covariance = np.diag([1e-4, 1e-4, 1e-4])
    benchmark = np.array([[0.4, 0.6, 0.0]])
    solver = PolicySolver(covariance, benchmark)
    solver.solve(np.array([0.1, 0.0, 1.0]))
    np.testing.assert_allclose(solver.last_weights[0], [0.6, 0.4, 0.0],
                               atol=2e-6, rtol=0)
