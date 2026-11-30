"""Independent arithmetic and FactorLasso API checks for quarterly research estimators."""
from types import SimpleNamespace
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "bootstrap_estimators.py"
sys.path.insert(0, str(MODULE_PATH.parent))
SPEC = importlib.util.spec_from_file_location("frontier_bootstrap_estimators_tested", MODULE_PATH)
estimators = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = estimators
SPEC.loader.exec_module(estimators)


def synthetic_case(n=100, split_credit=True):
    """Supply independent synthetic economic means and the frozen policy conventions."""
    factors = [f for f in estimators.FACTOR_FAMILIES if f not in ("Credit IG", "Credit HY", "Carry FX")
               if (f != "Credit" if split_credit else f not in ("Credit IG US", "Credit HY US"))]
    columns = ["US", "Gold", "PE", "PC"]
    config = {
        "covar_estimation_spec.model_type": "FACTOR_CLUSTER_GROUP_LASSO",
        "covar_estimation_spec.span_freq_dict": "{'ME': 60, 'QE': 40}",
        "covar_estimation_spec.cluster_cutoff_fraction": "0.6",
        "covar_estimation_spec.linkage_method": "ward",
        "covar_estimation_spec.distance_transform": "one_minus_rho",
        "covar_estimation_spec.dependence_measure": "pearson",
        "covar_estimation_spec.gerber_threshold": "0.5",
        "covar_estimation_spec.l1_weight": "0.0",
        "covar_estimation_spec.reg_lambda": "1e-05",
        "covar_estimation_spec.solver": "CLARABEL",
        "covar_estimation_spec.auto_sign_constraints": "True",
        "covar_estimation_spec.auto_sign_threshold_t": "1.0",
        "covar_estimation_spec.auto_sign_adaptive_weights": "True",
        "covar_estimation_spec.auto_sign_adaptive_floor": "0.5",
        "equilibrium_vol.return_freq": "ME",
        "equilibrium_vol.span_months": "60",
        "equilibrium_vol.use_log_returns": "True",
    }
    for family in set(estimators.FACTOR_FAMILIES.values()):
        config[f"family_sharpe_ratio.{family}"] = str(0.60 if family == "Private Equity" else 0.25)
    for factor in factors:
        config[f"factor_vol.{factor}"] = "0.07"
        config[f"basket.{factor}"] = "gated" if factor == "Private Equity" else ""
    rng = np.random.default_rng(419)
    x = rng.normal(0, 0.025, size=(n, len(factors)))
    x[:, 0] += 0.012
    x[:, factors.index("Private Equity")] += 0.008
    beta = np.zeros((4, len(factors)))
    beta[:, 0] = [1.1, 0.2, 0.7, 0.2]
    beta[:, factors.index("Commodities")] = [0, 1.2, 0, 0]
    beta[:, factors.index("Private Equity")] = [0, 0, 0.8, 0.5]
    y = x @ beta.T + rng.normal(0, 0.005, size=(n, 4)) + [0.002, -0.001, 0.004, 0.003]
    dates = pd.date_range("2001-03-31", periods=n, freq="QE")
    assets = pd.DataFrame({
        "sleeve": ["US", "Gold", "Private Equity", "Private Credit"],
        "frequency": ["ME", "ME", "QE", "QE"],
        "w_paper": [0.0, 0.25, 0.50, 0.50],
        "w_workbook": [0.0, 0.25, 1.0, 0.50],
        "equity_regional_addon": [0.002, 0, 0, 0],
        "factor_excess_cma": [0.04, 0.03, 0.035, 0.02],
        "alpha": [0.0, 0.02, 0.03, 0.02],
    }, index=columns)
    inputs = SimpleNamespace(
        assets=assets,
        factor_premia=pd.Series(np.linspace(0.005, 0.025, len(factors)), index=factors),
        manifest={"prod_config_snapshot": [
            {"Unnamed: 0": key, "value": value} for key, value in config.items()]},
    )
    return inputs, pd.DataFrame(y, index=dates, columns=columns), pd.DataFrame(x, index=dates, columns=factors)


@pytest.fixture(scope="module")
def fitted():
    """Share a FactorLasso fit while each test keeps its input copies local."""
    inputs, y, x = synthetic_case()
    return estimators.BootstrapEstimators(inputs, y, x), inputs, y, x


def test_weighted_moments_independent_reference():
    """Check weighted covariance with scalar sums, independently of numpy.cov."""
    data = np.array([[1., 3.], [2., 5.], [4., 4.], [6., 9.]])
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    mean, covariance = estimators.weighted_moments(data, weights)
    expected_mean = np.sum(weights[:, None] * data, axis=0)
    expected_covar = np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            expected_covar[i, j] = sum(
                weights[t] * (data[t, i] - expected_mean[i]) * (data[t, j] - expected_mean[j])
                for t in range(4)) / (1 - sum(weights ** 2))
    np.testing.assert_allclose(mean, expected_mean)
    np.testing.assert_allclose(covariance, expected_covar)


def test_jensen_bridge_includes_leverage_not_only_residual_variance():
    """A levered one-factor asset requires the full variance reconciliation."""
    raw, factors, log_alpha, jensen = estimators.arithmetic_residual_bridge(
        np.array([0.03]), np.array([0.018]), np.array([[0.01]]), np.array([[0.004]]),
        np.array([[2.0]]))
    np.testing.assert_allclose(raw, [0.156])
    np.testing.assert_allclose(log_alpha, [0.04])
    np.testing.assert_allclose(jensen, [0.02])
    np.testing.assert_allclose(raw, 2 * factors[:, 0] + log_alpha + jensen)
    assert not np.isclose(jensen[0], 2 * (0.018 - 4 * 0.004))


def test_historical_identity_and_economic_residual_alpha(fitted):
    """Verify the identity and residual mean independently in original units."""
    engine, _, y, x = fitted
    result = engine.baseline
    np.testing.assert_allclose(result.means["historical_full"], result.means["raw"], atol=1e-12)
    residuals = y.to_numpy() - x.to_numpy() @ result.betas.T
    for i, ticker in enumerate(y.columns):
        span = engine.spans[ticker]
        weights = pd.Series((1 - 2 / (span + 1)) ** np.arange(len(y) - 1, -1, -1))
        alpha = 4 * np.average(residuals[:, i], weights=weights)
        assert result.alpha_log[i] == pytest.approx(alpha, abs=1e-12)
    assert np.max(np.abs(result.alpha_log)) > 0.005


def test_current_policy_and_declared_spans(fitted):
    """Snapshot admission overrides the recorded source weight; weights outside [0, 1] fail."""
    engine, inputs, y, x = fitted
    assert engine.weights[2] == 0.5 and inputs.assets.loc["PE", "w_workbook"] == 1.0
    assert engine.spans == {"US": 20., "Gold": 20., "PE": 40., "PC": 40.}
    delta = engine.baseline.means["matf"] - engine.baseline.means["factor_only"]
    np.testing.assert_allclose(delta, engine.weights * engine.baseline.alpha)
    bad = SimpleNamespace(**vars(inputs))
    bad.assets = inputs.assets.copy()
    bad.assets.loc["PE", "w_paper"] = 1.1
    with pytest.raises(ValueError, match="admission weights must lie"):
        estimators.BootstrapEstimators(bad, y, x)


def test_prior_calibration_and_fixed_fundamental_channels(fitted):
    """PE 0.60 scales calibration volatility; covariance volatility is not substituted."""
    engine, _, y, x = fitted
    result = engine.baseline
    pe = engine.factor_names.index("Private Equity")
    assert result.factor_premia[pe] == pytest.approx(0.60 * result.diagnostics["premium_vols"][pe])
    for factor in engine.spec_dict["fixed_fundamental_factors"]:
        i = engine.factor_names.index(factor)
        assert result.factor_premia[i] == engine.frozen_premia[i]
    assert result.factor_premia[engine.factor_names.index("Fx")] == 0
    shock = np.zeros(len(engine.factor_names))
    shock[pe] = 0.1
    shifted = engine.fit(y, x, fixed_loadings=True, prior_shock=shock)
    assert shifted.factor_premia[pe] - result.factor_premia[pe] == pytest.approx(
        0.1 * result.diagnostics["premium_vols"][pe])
    shock[0] = 0.1
    with pytest.raises(ValueError, match="structural-premium"):
        engine.fit(y, x, fixed_loadings=True, prior_shock=shock)


def test_loadings_are_refitted_and_private_gate_is_preserved(fitted):
    """A changed economic exposure changes refitted betas but not the frozen diagnostic."""
    engine, _, y, x = fitted
    changed = y.copy()
    changed["US"] += 0.4 * x["Equity"]
    refitted = engine.fit(changed, x)
    fixed = engine.fit(changed, x, fixed_loadings=True)
    assert refitted.betas[0, 0] > fixed.betas[0, 0] + 0.2
    pe = engine.factor_names.index("Private Equity")
    assert np.max(np.abs(refitted.betas[:2, pe])) < 1e-7
    assert np.linalg.eigvalsh(refitted.raw_covar).min() > 0
    assert np.linalg.eigvalsh(refitted.matf_covar).min() > 0


def test_duplicate_source_dates_are_relabelled_and_pairing_validated(fitted):
    """Resampled source labels are not interpreted as repeated economic timestamps."""
    engine, _, y, x = fitted
    ids = np.tile(np.arange(20), 5)
    a = engine.fit(y.iloc[ids], x.iloc[ids])
    yy, xx = y.iloc[ids].copy(), x.iloc[ids].copy()
    yy.index = xx.index = pd.date_range("2000-03-31", periods=len(yy), freq="QE")
    b = engine.fit(yy, xx)
    np.testing.assert_allclose(a.means["matf"], b.means["matf"])
    xx.index = xx.index + pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="paired"):
        engine.fit(yy, xx)


def test_equal_weighted_control_matches_direct_sample_mean():
    """The uniform control recovers the full-history direct moment estimator."""
    inputs, y, x = synthetic_case(80)
    engine = estimators.BootstrapEstimators(inputs, y, x, equal_weighted=True)
    raw = 4 * y.mean().to_numpy() + 2 * y.var(ddof=1).to_numpy()
    np.testing.assert_allclose(engine.baseline.means["raw"], raw)
    np.testing.assert_allclose(engine.baseline.means["historical_full"], raw)
    assert set(engine.spans.values()) == {None}


def test_monthly_sensitivity_uses_monthly_spans_and_scaling():
    """The liquid-only variant changes units consistently and rejects quarterly assets."""
    inputs, y, x = synthetic_case(80)
    engine = estimators.BootstrapEstimators(
        inputs, y.iloc[:, :2], x, equal_weighted=True, annualization_factor=12)
    expected = 12 * y.iloc[:, :2].mean().to_numpy() + 6 * y.iloc[:, :2].var(ddof=1).to_numpy()
    np.testing.assert_allclose(engine.baseline.means["raw"], expected)
    np.testing.assert_allclose(engine.baseline.means["historical_full"], expected)
    assert engine.premium_span == 60
    with pytest.raises(ValueError, match="native-monthly"):
        estimators.BootstrapEstimators(inputs, y, x, annualization_factor=12)


def test_split_us_credit_channels_keep_distinct_fundamental_premia():
    """IG and HY retain their own spread inputs even when resampled volatility changes."""
    inputs, y, x = synthetic_case(80)
    expected = {"Credit IG US": 0.012, "Credit HY US": 0.037}
    for factor, premium in expected.items():
        inputs.factor_premia.loc[factor] = premium
    engine = estimators.BootstrapEstimators(inputs, y, x)
    changed = x.copy()
    changed["Credit IG US"] *= 2.0
    changed["Credit HY US"] *= 0.5
    fitted = engine.fit(y, changed)
    assert len(engine.factor_names) == 12
    assert "Credit" not in engine.factor_names
    assert engine.spec_dict["fixed_fundamental_factors"] == [
        "Equity", "Rates", "Credit IG US", "Credit HY US", "Credit EM"]
    for factor, premium in expected.items():
        position = engine.factor_names.index(factor)
        assert fitted.factor_premia[position] == premium
        assert not engine.structural_mask[position]
        assert engine.prior_mean[position] == 0.25
        shock = np.zeros(len(engine.factor_names))
        shock[position] = 0.1
        with pytest.raises(ValueError, match="structural-premium"):
            engine.fit(y, changed, fixed_loadings=True, prior_shock=shock)


def test_legacy_credit_snapshot_remains_an_explicit_supported_specification():
    """The archived eleven-factor specification remains usable for historical checks."""
    inputs, y, x = synthetic_case(80, split_credit=False)
    engine = estimators.BootstrapEstimators(inputs, y, x)
    assert len(engine.factor_names) == 11
    assert engine.spec_dict["fixed_fundamental_factors"] == [
        "Equity", "Rates", "Credit", "Credit EM"]
    position = engine.factor_names.index("Credit")
    assert engine.baseline.factor_premia[position] == inputs.factor_premia.loc["Credit"]


def test_current_prior_and_sign_policy_uses_instrument_flags_not_sleeve_labels():
    """Explicit eligible flags control the soft target and signs, irrespective of taxonomy."""
    inputs, y, x = synthetic_case(80)
    engine = estimators.BootstrapEstimators(inputs, y, x)
    engine.assets["pe_factor_exposure"] = [False, "True", "False", True]
    engine.assets["long_only_betas"] = [True, False, False, False]
    engine.config.update({
        "covar_estimation_spec.apply_ols_prior": "True",
        "covar_estimation_spec.prior_selection_type": "highest_r2",
        "covar_estimation_spec.pe_beta_prior": "1.0",
        "basket.Equity": "sign=+1.0",
        "basket.Rates Vol": "sign=-1.0",
    })
    tickers = list(y.columns)
    options = engine._beta_prior_options(tickers)
    assert options["apply_ols_prior"] is True
    assert options["prior_selection_type"] == "highest_r2"
    prior = options["factors_beta_prior"]
    assert prior.loc[["Gold", "PC"], "Private Equity"].eq(1.0).all()
    assert prior.loc[["US", "PE"]].isna().all().all()
    assert prior.drop(columns="Private Equity").isna().all().all()
    signs = engine._explicit_signs(tickers)
    assert signs["Private Equity"].tolist() == [0.0, 1.0, 0.0, 1.0]
    assert signs.loc[["US", "Gold", "PC"], "Equity"].eq(1.0).all()
    assert signs.loc[["US", "Gold", "PC"], "Rates Vol"].eq(-1.0).all()
    assert np.isnan(signs.loc["PE", "Equity"])
    assert np.isnan(signs.loc["PE", "Rates Vol"])
    engine.assets.loc["Gold", "pe_factor_exposure"] = "unknown"
    with pytest.raises(ValueError, match="must be boolean"):
        engine._beta_prior_options(tickers)


@pytest.mark.skipif(not hasattr(estimators.factorlasso.LassoModel, "apply_ols_prior"),
                    reason="the model's OLS prior policy requires the FactorLasso highest_r2 API")
def test_current_owner_automatic_beta_prior_is_reselected_for_each_draw(monkeypatch):
    """A changed strongest factor changes the FactorLasso prior rather than freezing its old label."""
    inputs, y, x = synthetic_case(80)
    inputs.assets["pe_factor_exposure"] = [False, False, True, True]
    inputs.assets["long_only_betas"] = [True, False, True, True]
    inputs.manifest["prod_config_snapshot"].extend([
        {"Unnamed: 0": "covar_estimation_spec.apply_ols_prior", "value": "True"},
        {"Unnamed: 0": "covar_estimation_spec.prior_selection_type", "value": "highest_r2"},
        {"Unnamed: 0": "covar_estimation_spec.pe_beta_prior", "value": "1.0"},
    ])
    models = []
    owner = estimators.factorlasso.LassoModel

    def capture_model(**kwargs):
        """Keep the actual fitted FactorLasso objects for independent target inspection."""
        model = owner(**kwargs)
        models.append(model)
        return model

    monkeypatch.setattr(estimators.factorlasso, "LassoModel", capture_model)
    engine = estimators.BootstrapEstimators(inputs, y, x)
    baseline = models[0]
    changed = y.copy()
    changed["US"] = 2.0 * x["Fx"] + 0.001
    engine.fit(changed, x)
    refitted = models[2]
    assert baseline.ols_r2_.loc["US"].idxmax() == "Equity"
    assert refitted.ols_r2_.loc["US"].idxmax() == "Fx"
    assert refitted.factors_beta_prior.drop(columns="Private Equity").isna().all().all()
    assert models[3].factors_beta_prior["Private Equity"].eq(1.0).all()


def test_dm_ig_soft_target_replaces_entire_eligible_prior_row_and_preserves_legacy_policy():
    """The declared flag fixes IG's target and removes the automatic EM target, not its beta."""
    inputs, y, x = synthetic_case(80)
    engine = estimators.BootstrapEstimators(inputs, y, x)
    engine.assets["pe_factor_exposure"] = [False, False, True, True]
    engine.assets["dm_ig_prior_eligible"] = ["True", "False", False, False]
    engine.config.update({
        "covar_estimation_spec.apply_ols_prior": "True",
        "covar_estimation_spec.prior_selection_type": "highest_r2",
        "covar_estimation_spec.pe_beta_prior": "1.0",
        "beta_prior_policy.dm_ig_beta_prior": "1.0",
        "beta_prior_policy.dm_ig_prior_other_factors": "0.0",
    })
    prior = engine._beta_prior_options(list(y.columns))["factors_beta_prior"]
    assert prior.loc["US", "Credit IG US"] == 1.0
    assert prior.loc["US"].drop("Credit IG US").eq(0.0).all()
    assert prior.loc["Gold"].isna().all()
    assert prior.loc[["PE", "PC"], "Private Equity"].eq(1.0).all()
    assert prior.loc[["PE", "PC"]].drop(columns="Private Equity").isna().all().all()
    # Historical snapshots do not declare this new policy, even if a caller
    # happens to retain the eligibility metadata in a wider input table.
    del engine.config["beta_prior_policy.dm_ig_beta_prior"]
    legacy = engine._beta_prior_options(list(y.columns))["factors_beta_prior"]
    assert legacy.loc[["US", "Gold"]].isna().all().all()
    pd.testing.assert_frame_equal(legacy.loc[["PE", "PC"]], prior.loc[["PE", "PC"]])


@pytest.mark.parametrize("prior,other", [("-1", "0"), ("inf", "0"), ("1", "0.1")])
def test_dm_ig_policy_rejects_invalid_penalty_targets(prior, other):
    """Unsupported target values fail explicitly instead of becoming a different model."""
    inputs, y, x = synthetic_case(80)
    engine = estimators.BootstrapEstimators(inputs, y, x)
    engine.assets["dm_ig_prior_eligible"] = [True, False, False, False]
    engine.config.update({
        "covar_estimation_spec.apply_ols_prior": "True",
        "beta_prior_policy.dm_ig_beta_prior": prior,
        "beta_prior_policy.dm_ig_prior_other_factors": other,
    })
    with pytest.raises(ValueError, match="DM IG"):
        engine._beta_prior_options(list(y.columns))


@pytest.mark.skipif(not hasattr(estimators.factorlasso.LassoModel, "apply_ols_prior"),
                    reason="the model's OLS prior policy requires the FactorLasso highest_r2 API")
def test_owner_dm_ig_override_removes_automatic_winner_and_keeps_loading_free(monkeypatch):
    """Explicit IG centres survive each draw even when EM or Fx wins automatic selection."""
    inputs, y, x = synthetic_case(80)
    inputs.assets["pe_factor_exposure"] = [False, False, True, True]
    inputs.assets["long_only_betas"] = [True, False, True, True]
    inputs.assets["dm_ig_prior_eligible"] = [True, False, False, False]
    inputs.manifest["prod_config_snapshot"].extend([
        {"Unnamed: 0": "covar_estimation_spec.apply_ols_prior", "value": "True"},
        {"Unnamed: 0": "covar_estimation_spec.prior_selection_type", "value": "highest_r2"},
        {"Unnamed: 0": "covar_estimation_spec.pe_beta_prior", "value": "1.0"},
        {"Unnamed: 0": "beta_prior_policy.dm_ig_beta_prior", "value": "1.0"},
        {"Unnamed: 0": "beta_prior_policy.dm_ig_prior_other_factors", "value": "0.0"},
        {"Unnamed: 0": "basket.Credit IG US", "value": "sign=+1.0"},
    ])
    y["US"] = 2.0 * x["Credit EM"] + 0.001
    models = []
    owner = estimators.factorlasso.LassoModel

    def capture_model(**kwargs):
        """Inspect the actual FactorLasso effective targets, not a surrogate estimator."""
        model = owner(**kwargs)
        models.append(model)
        return model

    monkeypatch.setattr(estimators.factorlasso, "LassoModel", capture_model)
    engine = estimators.BootstrapEstimators(inputs, y, x)
    baseline = models[0]
    assert baseline.ols_r2_.loc["US"].idxmax() == "Credit EM"
    assert baseline.ols_beta_prior_.loc["US", "Credit EM"] == pytest.approx(2.0)
    effective = baseline.effective_beta_prior_.loc["US"]
    assert effective["Credit IG US"] == 1.0
    assert effective.drop("Credit IG US").eq(0.0).all()
    ig = engine.factor_names.index("Credit IG US")
    assert engine.baseline.betas[0, ig] != pytest.approx(1.0, abs=1e-3)
    changed = y.copy()
    changed["US"] = 2.0 * x["Fx"] + 0.001
    engine.fit(changed, x)
    refitted = models[2]
    assert refitted.ols_r2_.loc["US"].idxmax() == "Fx"
    pd.testing.assert_series_equal(refitted.effective_beta_prior_.loc["US"], effective)
    assert models[3].factors_beta_prior["Private Equity"].eq(1.0).all()


def test_normalized_native_penalties_and_sign_policy_reach_bootstrap_fits(monkeypatch):
    """Quarter aggregation changes the ME loss units, not the QE penalty or valid mask."""
    inputs, y, x = synthetic_case()
    settings = {
        'covar_estimation_spec.loss_normalization': 'weight_sum',
        'covar_estimation_spec.reg_lambda_freq_dict': "{'ME': 0.0002, 'QE': 0.0003}",
        'covar_estimation_spec.auto_sign_use_fit_span': 'True',
        'covar_estimation_spec.auto_sign_variance': 'date',
    }
    inputs.manifest['prod_config_snapshot'].extend(
        {'Unnamed: 0': key, 'value': value} for key, value in settings.items())
    received = []
    original = estimators.factorlasso.LassoModel.fit

    def recording_fit(self, x, y, **kwargs):
        """Record the actual FactorLasso fit and then perform its numerical estimation."""
        received.append((tuple(y.columns), self.reg_lambda, self.loss_normalization,
                         self.auto_sign_use_fit_span, self.auto_sign_variance))
        return original(self, x=x, y=y, **kwargs)

    monkeypatch.setattr(estimators.factorlasso.LassoModel, 'fit', recording_fit)
    engine = estimators.BootstrapEstimators(inputs, y, x)
    assert len(received) == 2
    for columns, penalty, normalization, weighted_signs, variance in received:
        monthly = inputs.assets.loc[list(columns), 'frequency'].eq('ME').all()
        assert penalty == pytest.approx(3*0.0002 if monthly else 0.0003)
        assert normalization == 'weight_sum' and weighted_signs and variance == 'date'
    np.testing.assert_allclose(engine.baseline.means['historical_full'],
                               engine.baseline.means['raw'], atol=2e-12)


def test_carry_component_premia_follow_paired_draw_and_fx_release(monkeypatch):
    """A composite uses its two pricing volatilities, including repeated draw dates."""
    inputs, y, x = synthetic_case()
    components = x[['Carry G10', 'Carry EM']].copy()
    x = x.drop(columns=components.columns)
    x['Carry FX'] = np.log1p(np.expm1(components).mean(axis=1))
    inputs.factor_premia = inputs.factor_premia.drop(components.columns)
    inputs.factor_premia['Carry FX'] = 0.01
    inputs.assets['ExcludedFactor1'] = ['Fx', None, None, None]
    inputs.manifest['prod_config_snapshot'].extend([
        {'Unnamed: 0': 'factor_vol.Carry FX', 'value': None},
        {'Unnamed: 0': 'basket.Carry FX', 'value': 'vol_target=None | initial_volatility=0.05'},
        {'Unnamed: 0': 'covar_estimation_spec.auto_sign_excluded_factors', 'value': "('Fx',)"},
    ])
    inputs.manifest['carry_fx_component_returns'] = {
        'QE': {str(t.date()): row.to_dict() for t, row in components.iterrows()}}
    models = []
    original = estimators.factorlasso.LassoModel.fit

    def recorded(self, x, y, **kwargs):
        models.append(self)
        return original(self, x=x, y=y, **kwargs)

    monkeypatch.setattr(estimators.factorlasso.LassoModel, 'fit', recorded)
    engine = estimators.BootstrapEstimators(inputs, y, x)
    indices = np.r_[np.arange(50), np.arange(50)]
    fit = engine.fit(y.iloc[indices], x.iloc[indices])
    span, annual = engine.premium_span, engine.annualization_factor
    decay = 1 - 2/(span+1)
    values = components.iloc[indices].to_numpy()
    # Independent closed-form recursion for target-seeded second moments.
    weights = (1-decay)*decay**np.arange(len(values)-1, -1, -1)
    variance = decay**len(values)*0.05**2/annual + weights @ (values**2)
    expected = .25*np.sqrt(annual*variance).mean()
    actual = fit.factor_premia[engine.factor_names.index('Carry FX')]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
    assert all(tuple(model.auto_sign_excluded_factors) == ('Fx',) for model in models)
    assert abs(fit.betas[0, engine.factor_names.index('Fx')]) < 1e-8
