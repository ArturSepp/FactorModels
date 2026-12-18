"""Factor premia, scenarios, admission audit and factor history panels."""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import qis
from qis import TimePeriod, PerfParams, PerfStat

from . import style as es
from .inputs import mean_adjustment, scenario_change
from .policy import CAP1_IR_LIMIT, CAP2_SHARE_LIMIT, compute_sharpe_accounting

SCENARIO_HORIZON = 5.0          # years, the de-compounding divisor of eq:decompound
CAP3_KAPPA_AUDIT = 1.00         # the kappa the audit row prices
IDENTITY_TOL = 1e-10            # decimal p.a.
COMPONENT_FILE = 'factor_premium_component_inputs.json'
PREMIUM_SOURCE: Dict[str, str] = {
    'Equity': 'P-CAEY earnings yield',
    'Rates': 'OIS curve proxy + roll-down',
    'Credit': 'CDS spread net of expected loss, 50/50 blend',
    'Credit IG US': 'IG CDS spread net of expected loss, 50/50 blend',
    'Credit IG': 'IG spread net of expected loss',
    'Credit HY US': 'HY CDS spread net of expected loss, 50/50 blend',
    'Credit HY': 'HY spread net of expected loss',
    'Credit EM': 'Sovereign spread net of expected loss',
    'Carry G10': 'Equilibrium Sharpe prior',
    'Carry EM': 'Equilibrium Sharpe prior',
    'Carry FX': '50/50 component equilibrium premia',
    'Inflation': 'Equilibrium Sharpe prior',
    'Commodities': 'Equilibrium Sharpe prior',
    'Private Equity': 'Equilibrium Sharpe prior',
    'Rates Vol': 'Equilibrium Sharpe prior',
    'Fx': 'Zero premium (risk-only factor)',
}

# Display name and Bloomberg ticker of every basket leg, keyed by the base-panel alias that the
# manifest's factor_baskets group records. The snapshot freezes aliases, weights and vol targets
# but not tickers; the tickers are the Bloomberg identifiers of the factor definitions.
LEG_LABELS: Dict[str, Tuple[str, str]] = {
    'NDDUWI': ('MSCI World net total return', 'NDDUWI'),
    'TY1': ('US', 'TY1'),
    'RX1': ('Germany', 'RX1'),
    'G1': ('UK', 'G~1'),
    'JB1': ('Japan', 'JB1'),
    'CN1': ('Canada', 'CN1'),
    'XM1': ('Australia', 'XM1'),
    'Cr IG US': ('UBS CDX IG 5Y excess-return tracker', 'UISYMI5S'),
    'Cr HY US': ('UBS CDX HY 5Y excess-return tracker', 'UISYMH5S'),
    'CDX': ('UBS CDX HY 5Y excess-return tracker', 'UISYMH5S'),
    'Cr EM': (r'J.P.\ Morgan EM credit replication tracker, long', 'JCRECCEU'),
    'EM credit tracker': (r'J.P.\ Morgan EM credit replication tracker', 'JCRECCEU'),
    'Carry G10': ('constructed G10 carry factor', 'BSLFXC10'),
    'Carry EM': ('constructed EM carry factor', 'BSLFXCEM'),
    'Cy G10': ('Bloomberg G10 FX carry index', 'BSLFXC10'),
    'Cy EM': ('Bloomberg EM FX carry index', 'BSLFXCEM'),
    'In US': ('USD', 'BSWIZU10'),
    'In EU': ('EUR', 'BSWIZE10'),
    'BCOM': ('Bloomberg Commodity index', 'BCOM'),
    'NQ1': ('Nasdaq-100 future', 'NQ1'),
    'RTY': ('Russell 2000', 'RTY'),
    'LongRatesVol': ('Nomura long rates-volatility tracker', 'NMVVR1L'),
    'DXY': ('ICE US Dollar Index future', 'DX1'),
}
# Lead-in text of long-only multi-leg baskets whose legs share one instrument type.
BASKET_PREFIX: Dict[str, str] = {
    'Rates': '10-year government bond futures',
    'Inflation': '10-year zero-coupon inflation-swap trackers',
}
# Appendix C states one rebalancing anchor and one weekly EWMA span for every factor.
FACTOR_REBALANCING_FREQ = 'QE'
FACTOR_VOL_SPAN = 156           # weekly (W-WED) periods
HISTORY_START = '2004-12-31'      # last business day of 2004, so calendar 2005 is complete
BENCHMARK_FACTOR = 'Equity'       # the regression benchmark of tb:risk_factors_perf

# covariance specification of the model
CORR_FREQ = 'W-WED'
CORR_SPAN = 520                   # weeks, ~5 years
PERF_COLUMNS: List[PerfStat] = [PerfStat.PA_RETURN, PerfStat.VOL, PerfStat.SHARPE_RF0,
                                PerfStat.MAX_DD, PerfStat.SKEWNESS, PerfStat.ALPHA_AN,
                                PerfStat.BETA, PerfStat.R2, PerfStat.ALPHA_PVALUE]


def read_manifest_config(inputs, group: str) -> pd.Series:
    """one group of the manifest's prod_config_snapshot as a Series keyed by the suffix."""
    config = pd.DataFrame(inputs.manifest['prod_config_snapshot'])
    rows = config.loc[config['group'] == group]
    if rows.empty:
        raise ValueError(f"manifest carries no config group, got {group!r}")
    return pd.Series({name.split('.', 1)[1]: np.nan if value is None else float(value)
                      for name, value in zip(rows['Unnamed: 0'], rows['value'])})


def build_factor_premia(inputs, snapshot: Path) -> pd.DataFrame:
    """Premium, declared volatility, ratio and calibration anchor for each factor."""
    premia = inputs.factor_premia
    vols = pd.Series(np.sqrt(np.diag(inputs.factor_covar.values)), index=inputs.factor_covar.columns)
    if not premia.index.equals(vols.index):
        raise ValueError(f"factor order misaligned, got {list(premia.index)!r}")
    priors = read_manifest_config(inputs=inputs, group='matf_family_sharpe_ratios')
    config = {row['Unnamed: 0']: row['value']
              for row in inputs.manifest['prod_config_snapshot']}
    # IG/HY spread policies were stated in the frozen Appendix C but omitted
    # from the older manifest. Keep those declared inputs here, never read live
    # private configuration to annotate a frozen publication snapshot.
    credit_spreads = {'Credit IG': 100.0, 'Credit HY': 500.0,
                      'Credit IG US': 100.0, 'Credit HY US': 500.0,
                      'Credit EM': float(config.get('em_credit.historical_spread_bps', 350.0))}
    family = {'Carry G10': 'Carry', 'Carry EM': 'Carry', 'Carry FX': 'Carry'}
    anchors = []
    for factor in premia.index:
        if factor in credit_spreads:
            segment = 'IG' if ' IG' in factor else ('HY' if ' HY' in factor else 'EM')
            spread = float(config.get(f'credit.{segment}.historical_spread_bps',
                                      credit_spreads[factor]))
            anchors.append(f'Spread {spread:g} bp')
        elif factor == 'Credit':
            anchors.append('IG 100 / HY 500 bp')
        else:
            anchors.append(f"Sharpe {priors[family.get(factor, factor)]:.2f}")
    sources = [PREMIUM_SOURCE[f] for f in premia.index]
    for i, factor in enumerate(premia.index):
        if factor in ('Credit IG', 'Credit IG US') and float(
                config.get('credit.IG.migration_allowance_bps', 0.0)) > 0:
            sources[i] = 'IG spread net of default and migration'
    table = pd.DataFrame({'source': sources,
                         'anchor': anchors,
                         'premium_pct': 1e2 * premia,
                         'vol_pct': 1e2 * vols,
                         'ratio': premia / vols})
    component_inputs = json.loads((snapshot / COMPONENT_FILE).read_text('utf-8'))
    if inputs.tag != component_inputs['snapshot']:
        raise ValueError('Active exhibit requires matching frozen premium components')
    if inputs.tag == component_inputs['snapshot']:
        if inputs.manifest['valuation_date'] != component_inputs['valuation_date']:
            raise ValueError('premium component inputs have a different valuation date')
        current = pd.Series(np.nan, index=premia.index)
        long_run = premia.copy()
        for factor, values in component_inputs['equilibrium_fundamentals'].items():
            current[factor] = values['current_premium']
            long_run[factor] = priors[factor] * values['equilibrium_vol']
        for segment, values in component_inputs['credit'].items():
            factor = f'Credit {segment}'
            exposure = (float(config[f'credit_units.{segment}.matf_single_weight'])
                        * float(config[f'credit_units.{segment}.tracker_notional_per_nav']))
            loss = float(config.get(f'credit.{segment}.expected_loss_bps',
                                    values['expected_loss_bps']))
            loss += float(config.get(f'credit.{segment}.migration_allowance_bps', 0.0))
            spread = float(config.get(f'credit.{segment}.historical_spread_bps',
                                      credit_spreads[factor]))
            current[factor] = exposure * (values['current_spread_bps'] - loss) / 10000
            long_run[factor] = exposure * (spread - loss) / 10000
        weight = float(config['blend_weight_current'])
        fundamental = current.notna()
        np.testing.assert_allclose(
            weight * current[fundamental] + (1.0 - weight) * long_run[fundamental],
            premia[fundamental], atol=IDENTITY_TOL, rtol=0)
        table['current_premium_pct'] = 1e2 * current
        table['long_run_premium_pct'] = 1e2 * long_run
        # Exhibit 3 uses the same monthly pricing scale for every factor.
        # The frozen covariance and all portfolio computations stay unchanged.
        monthly_vols = pd.Series(component_inputs['monthly_ewma_vols']).reindex(premia.index)
        if not np.isfinite(monthly_vols).all() or not (monthly_vols > 0).all():
            raise ValueError('monthly EWMA volatility missing or invalid for a factor')
        table['vol_pct'] = 1e2 * monthly_vols
        table['ratio'] = premia / monthly_vols
    return table


def write_factor_premia_tex(table: pd.DataFrame,
                           output_dir: Path,
                           file_name: str = 'exhibit_nine_factors.tex',
                           ) -> Path:
    """drop-in replacement body for tab:nine_factors."""
    lines = ['% ===== tab:nine_factors — regenerated from the September 2026 calibration =====',
             '% Source: replication/run_replication.py and factor_premium_component_inputs.json.',
             '% Blended Premium = lambda_j; Vol follows the declared exhibit basis; percent p.a.',
             '% Long-run inputs print in tab:factor_construction, not in this exhibit.',
             '% Fundamental sources use the current 50/50 blend; structural sources use priors.',
             '']
    for factor, row in table.iterrows():
        source = ("Equilibrium Sharpe prior on each component"
                  if factor == "Carry FX" else row["source"])
        components = ''
        if 'current_premium_pct' in table.columns:
            current = (f"{row['current_premium_pct']:.2f}"
                       if pd.notna(row['current_premium_pct']) else r'\textemdash')
            components = f"{current} & {row['long_run_premium_pct']:.2f} & "
        lines.append(f"\t\t\t\t{es.factor_label(factor):<14s} & {source:<45s} & "
                     + components +
                     f"{row['premium_pct']:.2f} & {row['vol_pct']:.1f} & {row['ratio']:.2f} \\\\")
    return es.write_fragment(lines=lines, file_name=file_name, local_path=output_dir)


def build_admission_audit_table(inputs) -> pd.DataFrame:
    """the manuscript audit table over all six alternatives sleeves, including w = 0 rows."""
    assets = inputs.assets
    alternatives = assets.index[assets['asset_class'] == 'Alternatives']
    w = assets.loc[alternatives, 'w_paper']
    alpha = assets.loc[alternatives, 'alpha']
    admitted = w * alpha + 0.0            # + 0.0 normalises the signed zero of w = 0 rows
    before_alpha = assets.loc[alternatives, 'factor_excess_cma']   # beta' lambda + b_i of eq:cma2a
    excess = before_alpha + admitted
    table = pd.DataFrame({'sleeve': assets.loc[alternatives, 'sleeve'],
                          'excess_before_alpha_pct': 1e2 * before_alpha,
                          'w': w,
                          'alpha_pct': 1e2 * alpha,
                          'admitted_pct': 1e2 * admitted,
                          'excess_cma_pct': 1e2 * excess,
                          'share_pct': 1e2 * admitted / excess,
                          'ir': admitted / assets.loc[alternatives, 'resid_vol']})
    table['cap1'] = np.where(table['ir'] <= CAP1_IR_LIMIT + 1e-12, 'pass', 'FAIL')
    table['cap2'] = np.where(table['share_pct'] <= 1e2 * CAP2_SHARE_LIMIT + 1e-12, 'pass', 'FAIL')
    return table


def build_cap3_audit_row(inputs) -> pd.Series:
    """the portfolio-level Cap 3 row: raw claim against the budget kappa * SR2_MATFCMA."""
    assets = inputs.assets
    admitted = assets['w_paper'] * assets['alpha']
    raw_claim = float((admitted / assets['resid_vol']).pow(2).sum())
    attainable = float(compute_sharpe_accounting(inputs=inputs)['attainable'])
    budget = CAP3_KAPPA_AUDIT * attainable
    return pd.Series({'kappa': CAP3_KAPPA_AUDIT,
                      'raw_claim': raw_claim,
                      'attainable': attainable,
                      'budget': budget,
                      'skill_share': raw_claim / (attainable + raw_claim),
                      'verdict': 'pass' if raw_claim <= budget else 'FAIL'})


def write_admission_audit_tex(table: pd.DataFrame,
                              cap3: pd.Series,
                              output_dir: Path,
                              file_name: str = 'exhibit_admission_audit.tex',
                              ) -> Path:
    """drop-in replacement body for tab:admission_audit, with the sum IR^2 and Cap 3 lines."""
    lines = ['% ===== tab:admission_audit — regenerated from the September 2026 calibration =====',
             '% Source: replication/run_replication.py, assets.csv (baseline policy w_paper).',
             '% alpha_i is the EWMA residual mean of the model returns spec, not a',
             '% full-sample Jensen mean.',
             '% Extends the table with the portfolio claim line and the Cap 3 audit row.',
             '% Columns: excess CMA before alpha, alpha_i, w_i, w_i alpha_i, excess CMA, share, IR, cap failed.',
             '']
    for _, row in table.iterrows():
        alpha = (f"${row['alpha_pct']:.2f}$" if row['alpha_pct'] >= 0.0
                 else f"$-{abs(row['alpha_pct']):.2f}$")
        failed = [label for label, column in (('Cap~1', 'cap1'), ('Cap~2', 'cap2'))
                  if row[column] == 'FAIL']
        cap_cell = ' and '.join(failed) if failed else r'\textemdash'
        lines.append(f"\t\t\t\t{es.tex_escape(row['sleeve']):<17s} & "
                     f"{row['excess_before_alpha_pct']:.2f} & {alpha:>9s} & {row['w']:.2f} & "
                     f"{row['admitted_pct']:.2f} & {row['excess_cma_pct']:.2f} & "
                     f"{row['share_pct']:.2f} & {row['ir']:.2f} & {cap_cell} \\\\")
    lines.append(r"				\midrule")
    ratio = float(cap3['raw_claim']) / float(cap3['attainable'])
    lines.append(r'\multicolumn{9}{l}{Admission score $A_{adm}=\sum_i '
                 r'(w_i\alpha_i/\sigma_{\varepsilon,i})^2 = '
                 + f"{cap3['raw_claim']:.2f}$; \\quad achievable "
                 + f"$S^2_{{sys}}(\\boldsymbol\\lambda) = {cap3['attainable']:.2f}$; \\quad "
                 + f"ratio ${ratio:.2f}$." + r'} \\')
    # a second line: one line is wider than the nine columns and makes adjustbox shrink the table
    lines.append(r'\multicolumn{9}{l}{Cap~3 '
                 + ('passes' if ratio <= 1.0 else 'fails') + r' at $\kappa=1$ and '
                 + ('passes' if ratio <= 0.5 else 'fails') + r' at $\kappa=0.5$.} \\')
    lines.append('%')
    lines.append(f"% Cap 3 audit: admission score {cap3['raw_claim']:.8f} vs budget "
                 f"{cap3['budget']:.8f} (systematic SR2 = {cap3['attainable']:.8f}), "
                 f"admission-to-systematic ratio {ratio:.4f} -> "
                 f"{'passes' if ratio <= 1.0 else 'fails'} at kappa=1, {'passes' if ratio <= 0.5 else 'fails'} at kappa=0.5.")
    return es.write_fragment(lines=lines, file_name=file_name, local_path=output_dir)


def parse_factor_baskets(inputs) -> Dict[str, Dict]:
    """the manifest's factor_baskets group as {factor: legs, vol_target, rebalancing_freq, vol_span}."""
    config = pd.DataFrame(inputs.manifest['prod_config_snapshot'])
    rows = config.loc[config['group'] == 'factor_baskets']
    if rows.empty:
        raise ValueError(f"manifest carries no factor_baskets group, got snapshot {inputs.tag!r}")
    baskets = {}
    for name, value in zip(rows['Unnamed: 0'], rows['value']):
        value = str(value).split(' | backfill=', 1)[0].split(' | components=', 1)[0]
        legs_text, *fields = [part.strip() for part in str(value).split('|')]
        legs = {}
        for leg in legs_text.split(','):
            alias, weight = leg.strip().rsplit(':', 1)
            legs[alias.strip()] = float(weight)
        spec = {'legs': legs, 'vol_target': None, 'rebalancing_freq': None, 'vol_span': None}
        for field in fields:
            if field.startswith('vol_target='):
                target = field.split('=', 1)[1]
                spec['vol_target'] = None if target == 'None' else float(target)
            elif field.startswith('span='):
                spec['vol_span'] = int(field.split('=', 1)[1])
            elif '=' not in field and field != 'gated':
                spec['rebalancing_freq'] = field
        baskets[name.split('.', 1)[1]] = spec
    return baskets


def format_basket(factor: str,
                  legs: Dict[str, float],       # alias -> signed basket weight
                  ) -> str:
    """manuscript text of one basket: 'weight name (ticker)' per leg, signed for long-short baskets."""
    missing = [alias for alias in legs if alias not in LEG_LABELS]
    if missing:
        raise ValueError(f"basket leg without a ticker label in {factor!r}, got {missing!r}")
    if len(legs) == 1:
        alias, weight = next(iter(legs.items()))
        if weight != 1.0:
            raise ValueError(f"single-leg basket must carry weight one, got {factor!r}: {weight}")
        name, ticker = LEG_LABELS[alias]
        return f"{name} ({ticker})"
    if factor in BASKET_PREFIX:
        if min(legs.values()) < 0.0:
            raise ValueError(f"prefixed basket must be long-only, got {factor!r}: {legs!r}")
        items = [f"{weight:.2f} {LEG_LABELS[alias][0]} ({LEG_LABELS[alias][1]})"
                 for alias, weight in legs.items()]
        return f"{BASKET_PREFIX[factor]}: " + ', '.join(items)
    items = []
    for position, (alias, weight) in enumerate(legs.items()):
        name, ticker = LEG_LABELS[alias]
        sign = '' if position == 0 and weight > 0.0 else ('$+$ ' if weight > 0.0 else '$-$ ')
        items.append(f"{sign}{abs(weight):.2f} {name} ({ticker})")
    return ' '.join(items)


def build_factor_construction(inputs, anchors,
                              empirical_sr: Optional[pd.Series] = None,
                              ) -> pd.DataFrame:
    """basket legs, vol target sigma*, long-run input and empirical SR for every factor."""
    baskets = parse_factor_baskets(inputs=inputs)
    factors = list(inputs.factor_premia.index)
    if sorted(baskets) != sorted(factors):
        raise ValueError(f"factor_baskets and factor_premia disagree, got {sorted(baskets)!r}")
    vol_targets = read_manifest_config(inputs=inputs, group='factor_vols')
    # one source for the long-run input text: the anchors Exhibit 3 used to print
    rows = {}
    for factor in factors:
        spec = baskets[factor]
        if spec['vol_target'] is not None and spec['vol_target'] != vol_targets[factor]:
            raise ValueError(f"basket and factor_vols targets differ for {factor!r}, "
                             f"got {spec['vol_target']} vs {vol_targets[factor]}")
        expected_frequency = 'B' if factor == 'Carry FX' else FACTOR_REBALANCING_FREQ
        if (spec['rebalancing_freq'] != expected_frequency
                or spec['vol_span'] != FACTOR_VOL_SPAN):
            raise ValueError(f"Appendix C states {FACTOR_REBALANCING_FREQ} and span "
                             f"{FACTOR_VOL_SPAN} for every factor, got {factor!r}: "
                             f"{spec['rebalancing_freq']}, {spec['vol_span']}")
        rows[factor] = {'constituents': format_basket(factor=factor, legs=spec['legs']),
                        'net_weight': sum(spec['legs'].values()),
                        'vol_target': spec['vol_target'],
                        'long_run_input': anchors[factor],
                        'empirical_sr': (np.nan if empirical_sr is None
                                         else float(empirical_sr.get(factor, np.nan)))}
    return pd.DataFrame.from_dict(rows, orient='index')


def write_factor_construction_tex(table: pd.DataFrame,
                                  output_dir: Path,
                                  file_name: str = 'exhibit_factor_construction.tex',
                                  ) -> Path:
    """drop-in body for tab:factor_construction."""
    lines = ['% ===== tab:factor_construction — regenerated from the September 2026 calibration =====',
             '% Source: replication/run_replication.py. Legs, weights and sigma* from MANIFEST',
             '%   prod_config_snapshot factor_baskets; tickers from LEG_LABELS.',
             '% Long-run input: family Sharpe priors and credit spread anchors of the manifest.',
             '% Empirical SR from the same NAV performance calculation as S8, zero rf, a dash where the factor NAVs are absent.',
             '']
    for factor, row in table.iterrows():
        empirical = (r'\textemdash' if np.isnan(row['empirical_sr'])
                     else (f"{row['empirical_sr']:.2f}" if row['empirical_sr'] >= 0.0
                           else f"$-{abs(row['empirical_sr']):.2f}$"))
        target = ('None' if pd.isna(row['vol_target'])
                  else f"{1e2 * row['vol_target']:.0f}\\%")
        lines.append(f"\t\t\t\t{es.factor_label(factor):<14s} & {row['constituents']} & "
                     f"{target} & {row['long_run_input']} & "
                     f"{empirical} \\\\")
    return es.write_fragment(lines=lines, file_name=file_name, local_path=output_dir)


def build_factor_returns(inputs,
                         stress_year: int = 2022,
                         upside_year: int = 2023,
                         ) -> pd.DataFrame:
    """Calendar-year factor excess returns and linearly amortized 5Y bumps, with additivity checked.

    The NAVs are excess-return NAVs, so a calendar-year percentage change IS
    the year's factor excess return. The snapshot's stress and upside premia
    columns are asserted equal to those returns divided by SCENARIO_HORIZON.
    """
    annual = inputs.require_panel('factor_navs').resample('YE').last().pct_change().dropna()
    annual.index = annual.index.year
    for year in (stress_year, upside_year):
        if year not in annual.index:
            raise ValueError(f"scenario year absent from factor_navs, got {year!r}")
    scenarios = inputs.factor_premia_scenarios
    table = pd.DataFrame({'annual_stress_pct': 1e2 * annual.loc[stress_year],
                          'annual_upside_pct': 1e2 * annual.loc[upside_year],
                          'bump_stress_pct': 1e2 * scenarios['stress'],
                          'bump_upside_pct': 1e2 * scenarios['upside']})
    implied_stress = annual.loc[stress_year] / SCENARIO_HORIZON
    implied_upside = annual.loc[upside_year] / SCENARIO_HORIZON
    # The model's composite scenarios average component shocks. That differs
    # from compounding the daily-rebalanced blended portfolio over the year.
    if 'Carry FX' in annual.columns:
        components = inputs.manifest.get('carry_fx_component_annual_returns')
        if components is None:
            raise ValueError('Carry FX scenario verification requires component annual returns')
        implied_stress['Carry FX'] = np.mean(list(components[str(stress_year)].values())) / SCENARIO_HORIZON
        implied_upside['Carry FX'] = np.mean(list(components[str(upside_year)].values())) / SCENARIO_HORIZON
    table.attrs['stress_gap_bp'] = 1e4 * float((scenarios['stress'] - implied_stress).abs().max())
    table.attrs['upside_gap_bp'] = 1e4 * float((scenarios['upside'] - implied_upside).abs().max())
    table.attrs['scenario_recovered_annual_pct'] = 1e2 * SCENARIO_HORIZON * scenarios[
        ['stress', 'upside']]
    if max(table.attrs['stress_gap_bp'], table.attrs['upside_gap_bp']) > 1e4 * IDENTITY_TOL:
        raise ValueError(f"scenario columns do not match annual-return policy, "
                         f"got max gap {table.attrs['stress_gap_bp']!r} bp")
    return table


def assert_scenario_additivity(inputs) -> float:
    """CMA_scenario == CMA_base + betas @ Delta f exactly; return the max gap in bp."""
    assets = inputs.assets
    base = assets['factor_excess_cma'] + assets['w_paper'] * assets['alpha']
    gaps = []
    for scenario in ('stress', 'upside'):
        bump = inputs.factor_premia_scenarios[scenario]
        direct = base + scenario_change(inputs, scenario).to_numpy()
        rebuilt = (assets[f'{scenario}_total_cma'] - assets['rf_rate']
                   if f'{scenario}_total_cma' in assets else
                   inputs.betas.values @ (inputs.factor_premia + bump).values
                   + mean_adjustment(inputs) + assets['w_paper'] * assets['alpha'])
        gaps.append(float((direct - rebuilt).abs().max()))
    max_gap = max(gaps)
    if max_gap > IDENTITY_TOL:
        raise ValueError(f"scenario CMAs are not additive, got max gap {max_gap!r}")
    return 1e4 * max_gap


def write_factor_returns_tex(table: pd.DataFrame,
                             output_dir: Path,
                             stress_year: int = 2022,
                             upside_year: int = 2023,
                             file_name: str = 'exhibit_factor_returns.tex',
                             ) -> Path:
    """drop-in replacement body for tab:factor_returns."""
    lines = ['% ===== tab:factor_returns — regenerated from the September 2026 calibration =====',
             '% Source: replication/run_replication.py, factor_navs.csv (calendar-year',
             '%   excess returns) + factor_premia.csv stress/upside columns.',
             '% The stress and upside premia columns are the linearly amortized',
             f'%   5Y bumps Delta f = f_annual / {SCENARIO_HORIZON:.0f}, not base + bump. Verified to',
             f"%   {max(table.attrs['stress_gap_bp'], table.attrs['upside_gap_bp']):.1e} bp.",
             '% Annual columns print to one decimal.',
             '% A value that rounds to zero keeps the sign of the unrounded value.',
             '']
    for factor, row in table.iterrows():
        def signed(value: float, decimals: int) -> str:
            if value == 0.0:
                return f"${0.0:.{decimals}f}$"
            # a value that rounds to zero keeps the sign of the unrounded value: -0.04 prints -0.0
            sign = '+' if value > 0.0 else '-'
            return f"${sign}{abs(round(value, decimals)):.{decimals}f}$"
        lines.append(f"\t\t\t\t{es.factor_label(factor):<14s} & "
                     f"{signed(row['annual_stress_pct'], 1):>10s} & "
                     f"{signed(row['annual_upside_pct'], 1):>10s} & & "
                     f"{signed(row['bump_stress_pct'], 1):>9s} & "
                     f"{signed(row['bump_upside_pct'], 1):>9s} \\\\")
    lines.append('%')
    lines.append(f"% Note for the caption: the scenario years are calendar {stress_year} "
                 f"(stress) and {upside_year} (upside).")
    return es.write_fragment(lines=lines, file_name=file_name, local_path=output_dir)


def build_factor_performance(navs: pd.DataFrame) -> pd.DataFrame:
    """per-factor excess-return performance and vs-Equity regression statistics."""
    if BENCHMARK_FACTOR not in navs.columns:
        raise ValueError(f"benchmark factor absent, got {list(navs.columns)!r}")
    perf_params = PerfParams(freq='ME')
    table = qis.compute_ra_perf_table_with_benchmark(prices=navs,
                                                     benchmark=BENCHMARK_FACTOR,
                                                     perf_params=perf_params)
    return table[[stat.to_str() for stat in PERF_COLUMNS]].reindex(navs.columns)


def format_factor_performance(table: pd.DataFrame) -> pd.DataFrame:
    """the printed exhibit frame: percent, ratio, and p-value formatting per column."""
    formatted = pd.DataFrame(index=[es.factor_label(f) for f in table.index])
    formatted['P.a. return'] = [f"{1e2 * v:.2f}%" for v in table[PerfStat.PA_RETURN.to_str()]]
    formatted['Vol'] = [f"{1e2 * v:.2f}%" for v in table[PerfStat.VOL.to_str()]]
    formatted['Sharpe'] = [f"{v:.2f}" for v in table[PerfStat.SHARPE_RF0.to_str()]]
    formatted['Max DD'] = [f"{1e2 * v:.0f}%" for v in table[PerfStat.MAX_DD.to_str()]]
    formatted['Skewness'] = [f"{v:.2f}" for v in table[PerfStat.SKEWNESS.to_str()]]
    formatted['An Alpha'] = [f"{1e2 * v:.2f}%" for v in table[PerfStat.ALPHA_AN.to_str()]]
    formatted['Beta'] = [f"{v:.2f}" for v in table[PerfStat.BETA.to_str()]]
    formatted['R2'] = [f"{1e2 * v:.0f}%" for v in table[PerfStat.R2.to_str()]]
    formatted['p-Alpha'] = [f"{v:.2f}" for v in table[PerfStat.ALPHA_PVALUE.to_str()]]
    return formatted


def write_factor_performance_tex(table: pd.DataFrame,
                                 snapshot_tag: str,
                                 output_dir: Path,
                                 file_name: str = 'exhibit_risk_factors_perf.tex',
                                 ) -> Path:
    """the tb:risk_factors_perf rows: the printed frame of format_factor_performance as a tex fragment.

    Percent signs move to the column header of the manuscript table and negative entries
    print with a math-mode minus.
    """
    formatted = format_factor_performance(table=table)
    lines = [
        '% ===== tb:risk_factors_perf rows =====',
        f"% Source: replication/run_replication.py on cma_data snapshot {snapshot_tag}.",
        '% Columns: factor, p.a. return (%), vol (%), Sharpe (rf=0), max drawdown (%), skewness,',
        '%   annualized alpha (%), beta and R2 (%) to the Equity factor, p-value of alpha.',
        '',
    ]
    for factor, row in formatted.iterrows():
        cells = [f"{factor:<14s}"] + [es.tex_number(value) for value in row]
        lines.append("\t\t\t\t" + ' & '.join(cells) + " \\\\")
    return es.write_fragment(lines=lines, file_name=file_name, local_path=output_dir)


def build_production_correlation_matrix(inputs) -> pd.DataFrame:
    """Render the exact frozen risk-model covariance as correlations and volatilities."""
    covariance = inputs.factor_covar
    vols = np.sqrt(np.diag(covariance.to_numpy()))
    correlation = covariance.to_numpy() / np.outer(vols, vols)
    np.fill_diagonal(correlation, vols)
    labels = es.factor_labels(covariance.columns)
    table = pd.DataFrame(correlation, index=labels, columns=labels)
    table.attrs.update(source='factor_covar.csv', snapshot=inputs.tag,
                       freq=CORR_FREQ, span=CORR_SPAN)
    return table


def write_correlation_matrix_tex(matrix: pd.DataFrame,
                                 snapshot_tag: str,
                                 output_dir: Path,
                                 file_name: str = 'exhibit_risk_factors_corr.tex',
                                 ) -> Path:
    """the tb:risk_factors_corr rows: lower-triangular correlations, percent volatilities on the diagonal."""
    if list(matrix.index) != list(matrix.columns):
        raise ValueError(f"correlation matrix labels differ by axis, got {list(matrix.index)!r} "
                         f"and {list(matrix.columns)!r}")
    lines = [
        '% ===== tb:risk_factors_corr rows =====',
        f"% Source: replication/run_replication.py on cma_data snapshot {snapshot_tag}.",
        '% Lower triangle: EWMA correlations of the risk-model covariance; diagonal: annualized',
        '%   volatility in percent.',
        '',
    ]
    for i, factor in enumerate(matrix.index):
        cells = [f"{factor:<14s}"]
        for j in range(len(matrix.columns)):
            if j < i:
                cells.append(es.tex_number(f"{matrix.iat[i, j]:.2f}"))
            elif j == i:
                cells.append(f"{1e2 * matrix.iat[i, i]:.1f}\\%")   # annualized volatility
            else:
                cells.append('')
        lines.append("\t\t\t\t" + ' & '.join(cells) + " \\\\")
    return es.write_fragment(lines=lines, file_name=file_name, local_path=output_dir)


def build(inputs, selected, run):
    """Use NAVs only for the historical exhibits and the licensed S3 column."""
    panels = {}
    folder = run.figures
    if selected.keys() & {"3", "S3"}:
        premia = build_factor_premia(inputs, run.snapshot)
    if "3" in selected:
        table = premia
        write_factor_premia_tex(table, folder)
        panels["3"] = {"factors": table}
    if "5" in selected:
        audit = build_admission_audit_table(inputs)
        cap = build_cap3_audit_row(inputs)
        write_admission_audit_tex(audit, cap, folder)
        panels["5"] = {"sleeves": audit, "cap3": cap}
    if "8" in selected:
        returns = build_factor_returns(inputs)
        assert_scenario_additivity(inputs)
        write_factor_returns_tex(returns, folder)
        panels["8"] = {"scenarios": returns}
    sharpe = None
    if run.full and selected.keys() & {"S3", "S8"}:
        period = TimePeriod(HISTORY_START, inputs.manifest["valuation_date"])
        navs = period.locate(inputs.require_panel("factor_navs").asfreq("B", method="ffill"))
        performance = build_factor_performance(navs)
        sharpe = performance[PerfStat.SHARPE_RF0.to_str()]
        if "S8" in selected:
            write_factor_performance_tex(performance, inputs.tag, folder)
            panels["S8"] = {"performance": performance}
    if "S3" in selected:
        table = build_factor_construction(inputs, premia["anchor"], empirical_sr=sharpe)
        write_factor_construction_tex(table, folder)
        if sharpe is None:
            table = table.drop(columns="empirical_sr")
        panels["S3"] = {"factors": table}
    if "S9" in selected:
        matrix = build_production_correlation_matrix(inputs)
        write_correlation_matrix_tex(matrix, inputs.tag, folder)
        panels["S9"] = {"matrix": matrix}
    return panels
