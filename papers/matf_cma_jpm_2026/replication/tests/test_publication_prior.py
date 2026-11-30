"""Test the paper's selected joint OLS prior independently of the FactorLasso solver."""
import numpy as np
import pandas as pd
import pytest
from test_bootstrap_estimators import synthetic_case, estimators


def case():
    """Freeze a two-factor worksheet choice with a conditionally negative Inflation slope."""
    inputs,y,x=synthetic_case(n=160)
    inputs.assets['FactorPrior1']=['Rates',None,None,None]
    inputs.assets['FactorPrior2']=['Inflation',None,None,None]
    inputs.manifest['prod_config_snapshot'] += [
        {'Unnamed: 0':'beta_prior_policy.factor_for_prior','value':'worksheet_factor_columns'},
        {'Unnamed: 0':'covar_estimation_spec.apply_ols_prior','value':'True'},
        {'Unnamed: 0':'covar_estimation_spec.prior_selection_type','value':'highest_r2'},
    ]
    x['Inflation']=.8*x['Rates']+.2*x['Inflation']
    y['US']=.002+1.4*x['Rates']-.6*x['Inflation']
    return inputs,y,x


def test_selected_joint_ols_is_reestimated_on_each_draw():
    """The joint slopes, including the negative prior sign, match weighted least squares."""
    inputs,y,x=case()
    engine=estimators.BootstrapEstimators(inputs,y,x)
    assert engine._beta_prior_options(['US'])['factor_for_prior']['US']==('Rates','Inflation')
    assert engine._beta_prior_options(['US'])['named_set_max_vif'] is None
    assert engine.spec_dict['named_set_policy_source'] == 'pre_1_0_4_snapshot_joint_prior_geometry'
    for take in [np.arange(len(y)),np.random.default_rng(17).integers(0,len(y),len(y))]:
        yd,xd=engine._panels(y.iloc[take],x.iloc[take])
        span=engine.spans['US']
        fit=engine._fit_group(yd[['US']],xd,span)
        weights=(1-2/(span+1))**np.arange(len(y)-1,-1,-1)
        design=np.column_stack([np.ones(len(y)),xd[['Rates','Inflation']]])
        expected=np.linalg.lstsq(design*np.sqrt(weights[:,None]),yd.US*np.sqrt(weights),rcond=None)[0][1:]
        np.testing.assert_allclose(fit.effective_beta_prior_.loc['US',['Rates','Inflation']],expected,atol=1e-12)
        assert fit.derived_signs_.loc['US','Inflation']==-1
        assert fit.effective_beta_prior_.loc['US'].drop(['Rates','Inflation']).eq(0).all()


def test_explicit_named_set_conditioning_policy_is_preserved():
    """New recorded VIF limits stay explicit and demote a highly correlated pair."""
    inputs,y,x=case()
    inputs.manifest['prod_config_snapshot'].append(
        {'Unnamed: 0':'covar_estimation_spec.named_set_max_vif','value':'2.5'})
    with pytest.warns(UserWarning, match='named_set_demoted'):
        engine=estimators.BootstrapEstimators(inputs,y,x)
    assert engine._beta_prior_options(['US'])['named_set_max_vif'] == 2.5
    assert engine.spec_dict['named_set_max_vif'] == 2.5
    assert engine.spec_dict['named_set_policy_source'] == 'recorded_snapshot'
    yd,xd=engine._panels(y,x)
    with pytest.warns(UserWarning, match='named_set_demoted'):
        fit=engine._fit_group(yd[['US']],xd,engine.spans['US'])
    assert fit.effective_beta_prior_.loc['US','Inflation'] == 0.


def test_invalid_or_duplicate_worksheet_labels_fail():
    """A typo cannot silently fall back to the automatic selection."""
    for label in ['Rates','UNKNOWN']:
        inputs,y,x=case()
        inputs.assets.loc['US','FactorPrior2']=label
        with pytest.raises(ValueError,match='invalid worksheet prior'):
            estimators.BootstrapEstimators(inputs,y,x)
