"""
Snapshot-only LaTeX value tables: no optimizer, no randomness.

Regenerates, from the active frozen cut alone, the four manuscript tables whose
values are functions of the published config:

  tab:nine_factors    premium lambda_j (%), declared factor volatility (%),
                      and their ratio, with the premium-source column carried
                      forward from an earlier draft.
  tab:admission_audit per-sleeve excess CMA before alpha, alpha_i, w_i,
                      w_i alpha_i, excess CMA, share, IR, Cap 1 and Cap 2
                      verdicts (before alpha + w_i alpha_i = excess CMA),
                      extended with the
                      sum IR^2 line (= alpha_adm' D^-1 alpha_adm, the raw claim)
                      and a Cap 3 audit row testing that claim against the
                      budget kappa * SR2_MATFCMA at kappa = 1.
  tab:factor_construction
                      all twelve factors' basket legs (Bloomberg ticker and
                      weight) and vol target sigma* from the manifest's
                      factor_baskets, the long-run input (Sharpe prior or
                      credit spread anchor), and the empirical SR joined from
                      run_factor_history_exhibits.
  tab:factor_returns  calendar-2022 and calendar-2023 factor excess returns
                      reconstructed from factor_navs, and the linearly amortized
                      5Y bumps Delta f = f_annual / 5.

Scenario-column semantics, resolved on this cut: factor_premia['stress'] and
['upside'] ARE the linearly amortized bumps Delta f, not base + bump. They equal
the calendar-year returns divided by 5 to machine zero (asserted here and in a
private parity test), so the base premium is added back only where a
scenario CMA is required.

Units: snapshot quantities are decimal per annum; premia and vols print in
percent, shares in percent, IRs and basket weights dimensionless.
Main entry point: run_local_test(local_test).

Does not belong here: figures (the run_*_exhibits scripts), the Cap 3 grid
table and its figure, and any optimizer solve.
"""
# packages
import json
import numpy as np
import pandas as pd
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple
# project: paper reproduction package matf_cma_jpm_2026
import exhibit_style as es
from local_path import get_snapshot_path
from production_channels import mean_adjustment, scenario_change
from governed_cma_projection import (SNAPSHOT,
                                     CAP1_IR_LIMIT,
                                     CAP2_SHARE_LIMIT,
                                     load_paper_inputs,
                                     compute_sharpe_accounting,
                                     build_admission_audit)

SCENARIO_HORIZON = 5.0          # years, the de-compounding divisor of eq:decompound
CAP3_KAPPA_AUDIT = 1.00         # the kappa the audit row prices
IDENTITY_TOL = 1e-10            # decimal p.a.
EMPIRICAL_SR_FILE = 'factor_empirical_sr.csv'   # written by run_factor_history_exhibits
COMPONENT_FILE = 'factor_premium_component_inputs.json'

# values printed in an earlier draft, for the cross-checks. Percent p.a.
R2_ADMISSION_AUDIT: Dict[str, List[float]] = {
    'alpha_pct': [2.80, 1.85, -2.48, 3.58, 2.04, 13.93],
    'admitted_pct': [1.40, 0.93, 0.00, 3.58, 2.04, 3.48],
    'ir': [0.19, 0.19, 0.00, 0.83, 0.77, 0.23],
}
R2_FACTOR_RETURNS_ANNUAL: Dict[str, Tuple[float, float]] = {
    'Equity': (-19.0, 15.0), 'Rates': (-16.0, 0.0), 'Credit': (-1.0, 7.0),
    'Credit EM': (-10.796105, 2.853132), 'Carry G10': (-2.100349, 0.327421),
    'Carry EM': (13.124404, 4.447466),
    'Inflation': (4.0, -1.0), 'Commodities': (13.0, -10.0),
    'Private Equity': (-4.0, 5.0), 'Rates Vol': (5.0, -1.0), 'Fx': (12.0, -1.0),
}

# Premium-source text of tab:nine_factors, carried forward from an earlier draft.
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


def read_manifest_config(inputs, group: str) -> pd.Series:
    """one group of the manifest's prod_config_snapshot as a Series keyed by the suffix."""
    config = pd.DataFrame(inputs.manifest['prod_config_snapshot'])
    rows = config.loc[config['group'] == group]
    if rows.empty:
        raise ValueError(f"manifest carries no config group, got {group!r}")
    return pd.Series({name.split('.', 1)[1]: np.nan if value is None else float(value)
                      for name, value in zip(rows['Unnamed: 0'], rows['value'])})


# --------------------------------------------------------------------------
# tab:nine_factors
# --------------------------------------------------------------------------

def component_inputs_path(inputs) -> Path:
    """The premium component file: the copy inside the snapshot being read.

    The public snapshot carries the one copy of the keys the exhibits read, under the hash its manifest
    records and the loader verifies. An older private cut without its own copy falls back to the copy
    beside this script.
    """
    own = get_snapshot_path(inputs.tag) / COMPONENT_FILE
    return own if own.exists() else Path(__file__).with_name(COMPONENT_FILE)


def build_nine_factors(inputs) -> pd.DataFrame:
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
    component_inputs = json.loads(component_inputs_path(inputs=inputs).read_text('utf-8'))
    if inputs.tag == SNAPSHOT and inputs.tag != component_inputs['snapshot']:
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


def write_nine_factors_tex(table: pd.DataFrame,
                           file_name: str = 'exhibit_nine_factors.tex',
                           ) -> Path:
    """drop-in replacement body for tab:nine_factors."""
    lines = [f'% ===== tab:nine_factors — regenerated on cma_data snapshot {SNAPSHOT} =====',
             '% Source: replication/run_snapshot_tables.py and factor_premium_component_inputs.json.',
             '% Blended Premium = lambda_j; Vol follows the declared exhibit basis; percent p.a.',
             '% Long-run inputs print in tab:factor_construction, not in this exhibit.',
             '% Fundamental sources use the current 50/50 blend; structural sources use priors.',
             '']
    for factor, row in table.iterrows():
        components = ''
        if 'current_premium_pct' in table.columns:
            current = (f"{row['current_premium_pct']:.2f}"
                       if pd.notna(row['current_premium_pct']) else r'\textemdash')
            components = f"{current} & {row['long_run_premium_pct']:.2f} & "
        lines.append(f"\t\t\t\t{es.factor_label(factor):<14s} & {row['source']:<45s} & "
                     + components +
                     f"{row['premium_pct']:.2f} & {row['vol_pct']:.1f} & {row['ratio']:.2f} \\\\")
    return es.write_fragment(lines=lines, file_name=file_name)


# --------------------------------------------------------------------------
# tab:admission_audit, extended with the sum IR^2 line and a Cap 3 row
# --------------------------------------------------------------------------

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
                              file_name: str = 'exhibit_admission_audit.tex',
                              ) -> Path:
    """drop-in replacement body for tab:admission_audit, with the sum IR^2 and Cap 3 lines."""
    lines = [f'% ===== tab:admission_audit — regenerated on cma_data snapshot {SNAPSHOT} =====',
             '% Source: replication/run_snapshot_tables.py, assets.csv (baseline policy w_paper).',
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
    return es.write_fragment(lines=lines, file_name=file_name)


# --------------------------------------------------------------------------
# tab:factor_construction
# --------------------------------------------------------------------------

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


def build_factor_construction(inputs,
                              empirical_sr: Optional[pd.Series] = None,   # joined from run_factor_history_exhibits
                              ) -> pd.DataFrame:
    """basket legs, vol target sigma*, long-run input and empirical SR for every factor."""
    baskets = parse_factor_baskets(inputs=inputs)
    factors = list(inputs.factor_premia.index)
    if sorted(baskets) != sorted(factors):
        raise ValueError(f"factor_baskets and factor_premia disagree, got {sorted(baskets)!r}")
    vol_targets = read_manifest_config(inputs=inputs, group='factor_vols')
    # one source for the long-run input text: the anchors Exhibit 3 used to print
    anchors = build_nine_factors(inputs=inputs)['anchor']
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


def load_empirical_sr(local_path: Optional[Path] = None) -> Optional[pd.Series]:
    """the empirical Sharpe column of run_factor_history_exhibits if it has been produced, else None."""
    folder = es.FRAGMENTS_PATH if local_path is None else Path(local_path)
    file_path = folder / EMPIRICAL_SR_FILE
    if not file_path.exists():
        print(f"empirical SR column absent ({file_path.name}); "
              f"run run_factor_history_exhibits.py first — tab:factor_construction prints a placeholder")
        return None
    return pd.read_csv(file_path, index_col=0).iloc[:, 0]


def write_factor_construction_tex(table: pd.DataFrame,
                                  file_name: str = 'exhibit_factor_construction.tex',
                                  ) -> Path:
    """drop-in body for tab:factor_construction."""
    lines = [f'% ===== tab:factor_construction — regenerated on cma_data snapshot {SNAPSHOT} =====',
             '% Source: replication/run_snapshot_tables.py. Legs, weights and sigma* from MANIFEST',
             '%   prod_config_snapshot factor_baskets; tickers from LEG_LABELS.',
             '% Long-run input: family Sharpe priors and credit spread anchors of the manifest.',
             '% Empirical SR joined from run_factor_history_exhibits.py, zero rf; a dash where the factor NAVs are absent.',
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
    return es.write_fragment(lines=lines, file_name=file_name)


# --------------------------------------------------------------------------
# tab:factor_returns
# --------------------------------------------------------------------------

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
                             stress_year: int = 2022,
                             upside_year: int = 2023,
                             file_name: str = 'exhibit_factor_returns.tex',
                             ) -> Path:
    """drop-in replacement body for tab:factor_returns."""
    lines = [f'% ===== tab:factor_returns — regenerated on cma_data snapshot {SNAPSHOT} =====',
             '% Source: replication/run_snapshot_tables.py, factor_navs.csv (calendar-year',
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
    return es.write_fragment(lines=lines, file_name=file_name)


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def run_snapshot_tables_report(snapshot: str = SNAPSHOT,
                               save_outputs: bool = True,
                               ) -> Dict[str, pd.DataFrame]:
    """build all four snapshot tables, print them, and write the tex fragments."""
    inputs = load_paper_inputs(snapshot=snapshot)
    print('=' * 78)
    print(f"Snapshot-only tables, cut {snapshot}")
    print('=' * 78)

    nine_factors = build_nine_factors(inputs=inputs)
    print('\n--- tab:nine_factors ---')
    print(nine_factors.round({'premium_pct': 2, 'vol_pct': 1, 'ratio': 2}).to_string())

    audit = build_admission_audit_table(inputs=inputs)
    cap3 = build_cap3_audit_row(inputs=inputs)
    print('\n--- tab:admission_audit (baseline policy w_paper) ---')
    print(audit.round({'excess_before_alpha_pct': 2, 'w': 2, 'alpha_pct': 2, 'admitted_pct': 2,
                       'excess_cma_pct': 2, 'share_pct': 0, 'ir': 2}).to_string())
    print(f"\nportfolio claim sum IR^2 = {cap3['raw_claim']:.3f}; "
          f"Cap 3 budget at kappa = {cap3['kappa']:.2f} is {cap3['budget']:.3f} "
          f"(SR2_MATFCMA = {cap3['attainable']:.3f}) -> {cap3['verdict']}; "
          f"skill share {cap3['skill_share']:.0%}")
    # cross-check against the table of an earlier draft (bp tolerance, reported only)
    r2_audit = pd.DataFrame(R2_ADMISSION_AUDIT, index=audit.index)
    deltas = (audit[['alpha_pct', 'admitted_pct', 'ir']] - r2_audit).abs()
    print(f"\nmax |earlier draft - regenerated| on the admission-side inputs: "
          f"alpha {deltas['alpha_pct'].max():.4f} pp, "
          f"admitted {deltas['admitted_pct'].max():.4f} pp, IR {deltas['ir'].max():.4f} "
          f"(historical comparison only; the active model is {snapshot})")

    empirical_sr = load_empirical_sr()
    factor_construction = build_factor_construction(inputs=inputs, empirical_sr=empirical_sr)
    print('\n--- tab:factor_construction ---')
    print(factor_construction.round({'net_weight': 2, 'vol_target': 3, 'empirical_sr': 2}).to_string())
    additivity_gap_bp = assert_scenario_additivity(inputs=inputs)

    # the three configuration-tier tables are written before tab:factor_returns, whose factor
    # NAVs are licensed: without them build_factor_returns stops with the loader's message
    if save_outputs:
        write_nine_factors_tex(table=nine_factors)
        write_admission_audit_tex(table=audit, cap3=cap3)
        write_factor_construction_tex(table=factor_construction)

    factor_returns = build_factor_returns(inputs=inputs)
    print('\n--- tab:factor_returns ---')
    print(factor_returns.round(2).to_string())
    recovered = factor_returns.attrs['scenario_recovered_annual_pct'].rename(
        columns={'stress': 'recovered_stress_pct', 'upside': 'recovered_upside_pct'})
    print("\nscenario annual returns: NAV-computed versus factor_premia x 5:")
    print(pd.concat([factor_returns[['annual_stress_pct', 'annual_upside_pct']], recovered],
                    axis=1).round(6).to_string())
    print(f"\nde-compounding gap: stress {factor_returns.attrs['stress_gap_bp']:.2e} bp, "
          f"upside {factor_returns.attrs['upside_gap_bp']:.2e} bp")
    print(f"scenario additivity gap: {additivity_gap_bp:.2e} bp")
    r2_annual = pd.DataFrame.from_dict(R2_FACTOR_RETURNS_ANNUAL, orient='index',
                                       columns=['annual_stress_pct', 'annual_upside_pct'])
    annual_delta = (factor_returns[r2_annual.columns] - r2_annual)
    print("\nannual returns of an earlier draft vs regenerated (pp; |delta| > 0.5 is beyond "
          "that draft's integer print precision):")
    print(pd.concat([r2_annual.add_prefix('r2_'),
                     factor_returns[r2_annual.columns].round(2),
                     annual_delta.round(2).add_prefix('delta_')], axis=1).to_string())

    if save_outputs:
        write_factor_returns_tex(table=factor_returns)
    return {'nine_factors': nine_factors, 'admission_audit': audit,
            'factor_construction': factor_construction, 'factor_returns': factor_returns,
            'cap3_audit': cap3.to_frame('value')}


class LocalTests(str, Enum):
    ALL_TABLES = 'all_tables'
    FACTOR_RETURNS_SEMANTICS = 'factor_returns_semantics'


def run_local_test(local_test: LocalTests) -> None:
    """Run local tests for development and debugging purposes."""
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 500)
    pd.set_option('display.width', 250)

    if local_test == LocalTests.ALL_TABLES:
        run_snapshot_tables_report()

    elif local_test == LocalTests.FACTOR_RETURNS_SEMANTICS:
        inputs = load_paper_inputs()
        print(build_factor_returns(inputs=inputs).round(4).to_string())

    else:
        raise NotImplementedError(f"{local_test}")


if __name__ == '__main__':
    run_local_test(local_test=LocalTests.ALL_TABLES)
