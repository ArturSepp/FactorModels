"""Additive bootstrap cache fields preserve historical means and covariance bytes."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bootstrap_common_horizon
import run_bootstrap_common_horizon as runner


def test_cache_persists_gls_inputs_without_changing_existing_arrays(tmp_path, monkeypatch):
    """A cache can replay GLS without reconstructing its historical covariance inputs."""
    b = np.array([[1., .2], [.1, 1.], [.7, .5]])
    sf = np.array([[.03, .004], [.004, .02]])
    d = np.array([.01, .015, .008])
    alpha = np.array([.01, .02, -.01])
    means = {'factor_only': np.array([.03, .02, .04]),
             'matf': np.array([.035, .03, .04])}
    fitted = SimpleNamespace(betas=b, alpha=alpha, factor_covar=sf, means=means,
                            raw_covar=np.eye(3)*.05, matf_covar=b@sf@b.T+np.diag(d))
    estimator = SimpleNamespace(baseline=fitted, fit=lambda y, x: fitted)
    panel = SimpleNamespace(assets=pd.DataFrame(np.zeros((4, 3)), columns=['a','b','c']),
                            factors=pd.DataFrame(np.zeros((4, 2)), columns=['f','g']))
    ids = np.array([[0,1],[1,2],[2,3],[3,0]])
    monkeypatch.setattr(bootstrap_common_horizon, 'paired_bootstrap_indices',
                        lambda *a, **kw: ids)
    args = SimpleNamespace(draws=2, block=2, seed=42, workers=1, equal_weighted=False)
    arrays = runner.estimate_draws(None, panel, estimator, args, tmp_path)
    with np.load(tmp_path/'estimator_draws.npz', allow_pickle=False) as saved:
        for key in ['betas','alpha','raw_covar','matf_covar']:
            expected = np.stack([getattr(fitted,key)]*2)
            np.testing.assert_array_equal(saved[key], expected)
        np.testing.assert_array_equal(saved['means_matf'], np.stack([means['matf']]*2))
        np.testing.assert_allclose(saved['residual_variances'], np.stack([d]*2), atol=1e-15)
        np.testing.assert_array_equal(saved['factor_covariance'], np.stack([sf]*2))
        np.testing.assert_array_equal(saved['baseline_betas'], b)
        np.testing.assert_allclose(saved['baseline_residual_variances'], d, atol=1e-15)
        np.testing.assert_array_equal(saved['baseline_factor_covariance'], sf)
        np.testing.assert_array_equal(saved['asset_names'], panel.assets.columns)
        np.testing.assert_array_equal(saved['factor_names'], panel.factors.columns)
        np.testing.assert_array_equal(saved['admitted_alpha'], np.stack([means['matf']-means['factor_only']]*2))
        assert saved['solver_success'].all()
    np.testing.assert_array_equal(arrays['indices'], ids)
