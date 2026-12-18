"""Benchmark-relative allocation and the illustrative alpha budget in Exhibits 1, 5 and 6."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from factormodels.gls_diagnostic import sharpe_accounting as sa
from optimalportfolios import Constraints, ConstraintEnforcementType, OptimiserConfig, wrapper_maximise_alpha_over_tre

from . import style as es
from .inputs import load_cma_data, scenario_change

MANDATE = "Balanced with Alts"
BAND = 0.50
TE_CONSTRAINT = 0.015
FLOOR_SIGMA_MULTIPLE = 1.0
CAP1_IR_LIMIT = CAP2_SHARE_LIMIT = 0.50
PaperInputs = load_cma_data().PaperInputs
KAPPA = 0.50
PRODUCTION = 'Production'
COMPLIANT = 'Illustrative compliant'
FEASIBILITY_TOL = 1e-7  # numerical tolerance of the existing mandate solver


def build_moments(inputs,
                  admission_scale: float = 1.0,            # s on the admitted-alpha channel
                  admission_weights: Optional[pd.Series] = None,   # default: w_paper column
                  ) -> Tuple[pd.DataFrame, pd.Series, float]:
    """Sigma, the excess CMA vector, and the reference cash rate on the paper universe.

    admission_scale is the dial s of the main text: the admitted-alpha channel
    enters as s * w_i * alpha_i, so s = 0 is the pure market-return book and
    s = 1 is the baseline policy. The factor-implied component never scales.
    """
    if admission_scale < 0.0:
        raise ValueError(f"admission scale must be non-negative, got {admission_scale!r}")
    assets = inputs.assets
    betas = inputs.betas.values
    sigma = betas @ inputs.factor_covar.values @ betas.T + np.diag(assets['resid_vol'].values ** 2)
    covar = pd.DataFrame(sigma, index=assets.index, columns=assets.index)
    w = assets['w_paper'] if admission_weights is None else admission_weights.reindex(assets.index)
    if w.isna().any():
        raise ValueError(f"admission weights carry NaN after reindex, got {list(w[w.isna()].index)!r}")
    mu_x = (assets['factor_excess_cma'] + admission_scale * w * assets['alpha']).rename('mu_excess')
    return covar, mu_x, float(assets['rf_rate'].iloc[0])


def get_benchmark(inputs, mandate: str = MANDATE) -> pd.Series:
    """one mandate benchmark reindexed onto the snapshot asset order, NaN-checked."""
    weights = load_cma_data().get_benchmark_weights(mandate=mandate).reindex(inputs.assets.index)
    if weights.isna().any():
        raise ValueError(f"benchmark misaligned with the snapshot universe, "
                         f"got NaN for {list(weights[weights.isna()].index)!r}")
    return weights


def solve_mandate(covar: pd.DataFrame,
                  cmas: pd.Series,
                  benchmark_weights: pd.Series,
                  band: float = BAND,                       # box half-width around the benchmark
                  tracking_err_vol_constraint: float = TE_CONSTRAINT,
                  solver: str = "CLARABEL",
                  ) -> pd.Series:
    """the mandate solve: max excess alpha over tracking error, boxed and fully invested."""
    if not 0.0 < band <= 1.0:
        raise ValueError(f"band must lie in (0, 1], got {band!r}")
    constraints = Constraints(min_weights=(1.0 - band) * benchmark_weights,
                              max_weights=(1.0 + band) * benchmark_weights,
                              benchmark_weights=benchmark_weights,
                              weights_0=benchmark_weights.rename('Current'),
                              constraint_enforcement_type=ConstraintEnforcementType.FORCED_CONSTRAINTS,
                              tracking_err_vol_constraint=tracking_err_vol_constraint)
    weights, _ = wrapper_maximise_alpha_over_tre(pd_covar=covar,
                                                 alphas=cmas,
                                                 benchmark_weights=benchmark_weights,
                                                 constraints=constraints,
                                                 weights_0=None, optimiser_config=OptimiserConfig(solver=solver))
    if weights.isna().any():
        raise ValueError(f"mandate solve returned NaN weights for "
                         f"{list(weights[weights.isna()].index)!r}")
    return weights


def report_portfolio(weights: pd.Series,
                     covar: pd.DataFrame,
                     cmas: pd.Series,
                     rf_rate: float,
                     inputs,
                     benchmark_weights: Optional[pd.Series] = None,
                     ) -> pd.Series:
    """the reporting layer: excess and total expected return, volatility, Sharpe, class split."""
    excess = float(cmas @ weights)
    vol = float(np.sqrt(weights @ covar.values @ weights))
    split = weights.groupby(inputs.assets['asset_class']).sum()
    stats = {'excess_return': excess,
             'total_return': excess + rf_rate,
             'vol': vol,
             'excess_sharpe': excess / vol,
             'bonds': float(split.get('Bonds', 0.0)),
             'equities': float(split.get('Equities', 0.0)),
             'alternatives': float(split.get('Alternatives', 0.0))}
    if benchmark_weights is not None:
        active = weights - benchmark_weights
        stats['tracking_error'] = float(np.sqrt(active @ covar.values @ active))
    return pd.Series(stats)


def compute_sharpe_accounting(inputs: PaperInputs) -> pd.Series:
    """frictionless ceiling, attainable systematic content, and FPIR of the universe."""
    lam, sigma_f = inputs.factor_premia, inputs.factor_covar
    residual = inputs.assets['resid_vol'].pow(2)
    ceiling = sa.factor_ceiling(lam, sigma_f)
    attainable = sa.achievable_sharpe2(lam, sigma_f, inputs.betas, residual)
    return pd.Series({'ceiling': ceiling,
                      'attainable': attainable,
                      'fpir': attainable / ceiling})


def build_admission_audit(inputs: PaperInputs,
                          admission_weights: Optional[pd.Series] = None,  # default: w_paper column
                          ) -> pd.DataFrame:
    """per-sleeve caps audit: admitted alpha, IR (Cap 1), above-factor share (Cap 2)."""
    assets = inputs.assets
    w = assets['w_paper'] if admission_weights is None else admission_weights
    admitted = w * assets['alpha']
    excess = assets['factor_excess_cma'] + admitted
    audit = pd.DataFrame({'sleeve': assets['sleeve'],
                          'w': w,
                          'alpha': assets['alpha'],
                          'admitted': admitted,
                          'ir': admitted / assets['resid_vol'],
                          'share': admitted / excess.where(excess.abs() > 1e-12)})
    audit['cap1'] = np.where(audit['ir'] <= CAP1_IR_LIMIT + 1e-12, 'pass', 'FAIL')
    audit['cap2'] = np.where(audit['share'].fillna(0.0) <= CAP2_SHARE_LIMIT + 1e-12, 'pass', 'FAIL')
    return audit.loc[w > 0.0]


def project_onto_governed_set(inputs: PaperInputs,
                              kappa: float,
                              admission_weights: Optional[pd.Series] = None,  # default: w_paper column
                              ) -> pd.DataFrame:
    """enforce Cap 3 by uniform admission scaling; return the per-sleeve recut and CMA changes.

    theta = min(1, sqrt(kappa * SR2_MATFCMA / raw claim)) applied to every
    admission weight. Uniform scaling is the exact D^-1-metric projection under
    the constraint that only the admission weights move and move proportionally.
    """
    if kappa <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa!r}")
    assets = inputs.assets
    w = (assets['w_paper'] if admission_weights is None else admission_weights).astype(float)
    admitted = w * assets['alpha']
    raw = float((admitted / assets['resid_vol']).pow(2).sum())
    attainable = compute_sharpe_accounting(inputs=inputs)['attainable']
    budget = kappa * attainable
    theta = min(1.0, float(np.sqrt(budget / raw))) if raw > 0.0 else 1.0
    out = pd.DataFrame({'sleeve': assets['sleeve'],
                        'w': w,
                        'w_projected': theta * w,
                        'ir': admitted / assets['resid_vol'],
                        'ir_projected': theta * admitted / assets['resid_vol'],
                        'cma_change_bp': 1e4 * (theta - 1.0) * admitted})
    out = out.loc[w > 0.0]
    out.attrs['theta'] = theta
    out.attrs['budget'] = budget
    out.attrs['raw'] = raw
    out.attrs['rho_before'] = raw / (attainable + raw)
    out.attrs['rho_after'] = (theta ** 2 * raw) / (attainable + theta ** 2 * raw)
    return out


def build_compliant_admissions(inputs, kappa: float = KAPPA) -> pd.Series:
    """Uniform Cap 3 recut followed by sleeve clipping on the frozen positive-alpha cut."""
    if not 0.0 < kappa <= 1.0:
        raise ValueError('illustrative kappa must lie in (0, 1]')
    assets = inputs.assets
    production = assets['w_paper'].copy()
    if not production.between(0.0, 1.0).all():
        raise ValueError('baseline admissions must lie in [0, 1]')
    active = production > 0.0
    if not ((assets.loc[active, 'alpha'] > 0.0)
            & (assets.loc[active, 'factor_excess_cma'] > 0.0)
            & (assets.loc[active, 'resid_vol'] > 0.0)).all():
        raise ValueError('the illustrative clipping rule requires positive admitted-alpha inputs')
    recut = project_onto_governed_set(inputs=inputs, kappa=kappa)
    admissions = recut['w_projected'].reindex(assets.index, fill_value=0.0)
    cap1_weights = (CAP1_IR_LIMIT * assets.loc[active, 'resid_vol']
                    / assets.loc[active, 'alpha'])
    # For positive factor excess f and alpha a, wa/(f+wa) <= q is wa <= q*f/(1-q).
    cap2_weights = (CAP2_SHARE_LIMIT / (1.0 - CAP2_SHARE_LIMIT)
                    * assets.loc[active, 'factor_excess_cma'] / assets.loc[active, 'alpha'])
    admissions.loc[active] = np.minimum(
        admissions.loc[active], np.minimum(cap1_weights, cap2_weights))
    admissions.name = 'admission_weight'
    admissions.attrs.update(kappa=kappa, theta=float(recut.attrs['theta']),
                            budget=float(recut.attrs['budget']))
    return admissions


def audit_policy(inputs, admissions: pd.Series, budget: float) -> dict:
    """Evaluate all three policy caps without treating a raw budget as exact Sharpe content."""
    audit = build_admission_audit(inputs=inputs, admission_weights=admissions)
    raw_budget_used = float(audit['ir'].pow(2).sum())
    return {'sleeves': audit,
            'raw_budget_used': raw_budget_used,
            'cap3_budget': budget,
            'cap1': bool(audit['cap1'].eq('pass').all()),
            'cap2': bool(audit['cap2'].eq('pass').all()),
            'cap3': bool(raw_budget_used <= budget + 1e-12)}


def build_compliant_policy_example(inputs, solver, baseline=None) -> dict:
    """Compare baseline and compliant mandates against unchanged controls and floor."""
    assets = inputs.assets
    compliant = build_compliant_admissions(inputs=inputs)
    policies = {PRODUCTION: assets['w_paper'].copy(), COMPLIANT: compliant}
    covar_production, mu_production, rf_rate = build_moments(inputs=inputs)
    benchmark = get_benchmark(inputs=inputs)
    benchmark_stats = report_portfolio(
        weights=benchmark, covar=covar_production, cmas=mu_production,
        rf_rate=rf_rate, inputs=inputs, benchmark_weights=benchmark)
    floor_total = float(benchmark_stats['total_return']
                        - FLOOR_SIGMA_MULTIPLE * benchmark_stats['vol'])
    audits, statistics, weights, checks = {}, {}, {}, {}
    for label, admissions in policies.items():
        audit = audit_policy(inputs, admissions, budget=compliant.attrs['budget'])
        audits[label] = audit
        covar, mu_excess, candidate_rf = build_moments(
            inputs=inputs, admission_weights=admissions)
        book = (baseline if label == PRODUCTION and baseline is not None else
                solve_mandate(covar, mu_excess, benchmark, solver=solver))
        stats = report_portfolio(weights=book, covar=covar, cmas=mu_excess,
                                 rf_rate=candidate_rf, inputs=inputs,
                                 benchmark_weights=benchmark)
        # Scenario evaluation uses the base-optimized book and unchanged admitted alpha.
        stress_excess = (mu_excess
                         + scenario_change(inputs, 'stress'))
        stress = report_portfolio(weights=book, covar=covar, cmas=stress_excess,
                                  rf_rate=candidate_rf, inputs=inputs,
                                  benchmark_weights=benchmark)
        stats['stress_total'] = float(stress['total_return'])
        stats['floor_total'] = floor_total
        stats['floor_headroom'] = stats['stress_total'] - floor_total
        checks[label] = {
            'finite_weights': bool(np.isfinite(book.to_numpy()).all()),
            'full_investment': bool(abs(float(book.sum()) - 1.0) <= FEASIBILITY_TOL),
            'lower_box': bool((book >= (1.0 - BAND) * benchmark - FEASIBILITY_TOL).all()),
            'upper_box': bool((book <= (1.0 + BAND) * benchmark + FEASIBILITY_TOL).all()),
            'tracking_error': bool(stats['tracking_error'] <= TE_CONSTRAINT + FEASIBILITY_TOL),
            'scenario_floor': bool(stats['floor_headroom'] >= -FEASIBILITY_TOL),
            'unchanged_covariance': bool(np.allclose(covar, covar_production,
                                                    rtol=0.0, atol=1e-14)),
            'unchanged_cash_anchor': bool(candidate_rf == rf_rate),
            'admission_bounds': bool(admissions.between(0.0, 1.0).all()
                                     and (admissions <= assets['w_paper'] + 1e-12).all()),
        }
        if not all(checks[label].values()):
            raise AssertionError(f'{label}: mandate feasibility failed: {checks[label]}')
        statistics[label] = stats
        weights[label] = book
    if not all(audits[COMPLIANT][cap] for cap in ('cap1', 'cap2', 'cap3')):
        raise AssertionError('illustrative policy does not pass all three admission caps')
    return {'snapshot': inputs.tag, 'input_hashes': inputs.manifest['file_sha256'],
            'mandate': MANDATE,
            'kappa': KAPPA, 'theta': compliant.attrs['theta'],
            'cap1_ir_limit': CAP1_IR_LIMIT, 'cap2_share_limit': CAP2_SHARE_LIMIT,
            'tracking_error_limit': TE_CONSTRAINT, 'benchmark_box_half_width': BAND,
            'feasibility_tolerance': FEASIBILITY_TOL,
            'floor_sigma_multiple': FLOOR_SIGMA_MULTIPLE,
            'floor_total': floor_total, 'benchmark_production': benchmark_stats,
            'admissions': pd.DataFrame(policies), 'audits': audits,
            'statistics': pd.DataFrame(statistics),
            'weights': pd.DataFrame(weights), 'benchmark_weights': benchmark,
            'sleeves': assets['sleeve'], 'checks': checks}


def write_compliant_policy_outputs(result: dict, output_dir: Path, checks_dir: Path) -> None:
    """Write complete numeric evidence and a compact, generated two-panel table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    serial = dict(result)
    for key in ('benchmark_production', 'admissions', 'statistics', 'weights',
                'benchmark_weights', 'sleeves'):
        serial[key] = result[key].to_dict()
    serial['audits'] = {
        label: {key: value.to_dict(orient='index') if key == 'sleeves' else value
                for key, value in audit.items()}
        for label, audit in result['audits'].items()}
    serial['method'] = (
        'Illustrative feasible policy: kappa=0.5 uniform Cap 3 scaling followed by '
        'positive-alpha sleeve clipping for Caps 1 and 2; no optimality claim. '
        'Expected annual arithmetic returns, fixed baseline benchmark floor. '
        'The raw admission budget is a policy score, not an exact Sharpe decomposition.')
    json_path = checks_dir / 'compliant_policy.json'
    json_path.write_text(json.dumps(serial, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    audit = result['audits'][COMPLIANT]
    radial = result['theta'] * result['admissions'][PRODUCTION]
    clipped = result['admissions'][COMPLIANT] < radial - 1e-12
    clipped_names = list(result['sleeves'].loc[clipped])
    if clipped_names:
        # the note names the share cap as the binding one: verify it for every clipped sleeve
        clipped_shares = audit['sleeves'].loc[clipped[clipped].index, 'share']
        if not np.allclose(clipped_shares, result['cap2_share_limit'], rtol=0.0, atol=1e-9):
            raise ValueError('the note assumes that clipped sleeves sit at the above-factor share cap, '
                             f'got {clipped_shares.to_dict()!r}')
        joined = (clipped_names[0] if len(clipped_names) == 1
                  else ', '.join(clipped_names[:-1]) + ' and ' + clipped_names[-1])
        verb = 'is' if len(clipped_names) == 1 else 'are'
        clip_note = (f", and {joined} {verb} reduced further to a "
                     f"${100 * result['cap2_share_limit']:.0f}\\%$ above-factor share. ")
    else:
        clip_note = '. '
    statistics = result['statistics']
    cost_bp = 1e4 * float(statistics.loc['total_return', PRODUCTION] - statistics.loc['total_return', COMPLIANT])
    shift_pp = 1e2 * float(statistics.loc['alternatives', PRODUCTION] - statistics.loc['alternatives', COMPLIANT])
    panel = r'\begin{tabular*}{0.80\textwidth}{@{\extracolsep{\fill}}'   # both panels at one width
    lines = [
        f"% Generated by replication/run_replication.py; frozen {result['snapshot']} snapshot.",
        r'\begin{table}[!htb]',  # [H] left a third of page 12 empty once Exhibit 5 floats to the top of that page
        r'\captionof{table}{The Budgeted Alternative Costs ' + f'{cost_bp:.0f}'
        + r' Basis Points and Moves ' + f'{shift_pp:.1f}' + r' Points out of Alternatives}'
        r'\label{tab:compliant_policy}',
        r'\begin{center}\footnotesize',
        panel + 'lrrrr}', r'\toprule',
        r'\multicolumn{5}{l}{\textbf{Panel A. Admission policy}} \\',
        r'Sleeve & Baseline $w_i$ & Budgeted $w_i$ & $\mathit{IR}_i$ & Above-factor share \\',
        r'\midrule',
    ]
    for ticker, row in audit['sleeves'].iterrows():
        prod = result['admissions'].loc[ticker, PRODUCTION]
        lines.append(f"{row['sleeve']} & {prod:.2f} & {row['w']:.2f} & "
                     f"{row['ir']:.2f} & {100 * row['share']:.2f}\\% " + r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular*}', r'\par\medskip',
                  panel + 'lrr}', r'\toprule',
                  r'\multicolumn{3}{l}{\textbf{Panel B. Balanced mandate}} \\',
                  r'Statistic & Baseline & Budgeted alternative \\', r'\midrule'])
    # (key, label, as_percent, decimals): returns and volatilities at two decimals, weights at one
    rows = [('total_return', 'Total expected return', True, 2),
            ('vol', 'Annual volatility', True, 2),
            ('excess_sharpe', 'Expected excess Sharpe', False, 2),
            ('tracking_error', 'Tracking error', True, 2),
            ('alternatives', 'Alternatives allocation', True, 1),
            ('stress_total', 'Stress total expected return', True, 2)]
    for key, label, as_percent, decimals in rows:
        values = result['statistics'].loc[key]
        formatted = [f'{100 * values[col]:.{decimals}f}\\%' if as_percent
                     else f'{values[col]:.{decimals}f}'
                     for col in (PRODUCTION, COMPLIANT)]
        lines.append(f'{label} & {formatted[0]} & {formatted[1]} ' + r'\\')
    lines.extend([
        r'\bottomrule', r'\end{tabular*}', r'\end{center}',
        r'\small',
        r'NOTES: 2026 MATF-CMA, USD. Budgeted $w_i$ is the baseline weight times the common scale '
        + f"$s^*={result['theta']:.2f}$ at $\\kappa={result['kappa']:g}$" + clip_note
        + r'$\mathit{IR}_i$ and above-factor share refer to the budgeted weights and are calculated '
        r'from unrounded inputs. Sleeves with zero admission '
        r'are omitted. The stress return reprices each base-optimized portfolio under the 2022 '
        r'factor shocks with admitted alpha unchanged.',
        r'\end{table}',
    ])
    es.write_fragment(lines=lines, file_name='exhibit_compliant_policy.tex', local_path=output_dir)
    print(f'Numeric policy report written: {json_path}')


def build(model, run, baseline):
    """Return the policy panels checked against the reference CSV."""
    result = build_compliant_policy_example(model, run.solver, baseline)
    write_compliant_policy_outputs(result, run.figures, run.checks)
    return {key: result[key] for key in ("admissions", "statistics", "weights")}
