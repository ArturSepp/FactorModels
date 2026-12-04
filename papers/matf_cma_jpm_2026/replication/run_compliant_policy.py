"""A deterministic, illustrative policy that closes the three-cap admission audit.

Start with the existing Cap 3 uniform recut at kappa=0.5, then clip positive
admissions to the sleeve IR and above-factor-share limits. This is a feasible
example, not a nearest joint projection or an optimal committee policy.
Model inputs, factor premia, covariance, and the baseline benchmark
anchor for the one-sigma scenario floor remain fixed. The existing mandate
optimizer is run once per policy; the resulting book is then stress repriced.

Run with Python to write a machine-readable report and a manuscript table in
replication/figures. Returns and volatilities are annual decimal quantities;
the reported portfolio Sharpe is the expected EXCESS return divided by vol.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import exhibit_style as es
from production_channels import mean_adjustment, scenario_change
from governed_cma_projection import (
    SNAPSHOT, CAP1_IR_LIMIT, CAP2_SHARE_LIMIT, load_paper_inputs,
    build_admission_audit, project_onto_governed_set,
)
from run_admission_exhibits import FLOOR_SIGMA_MULTIPLE
from run_optimisation import (
    MANDATE, BAND, TE_CONSTRAINT, build_moments, get_benchmark,
    solve_mandate, report_portfolio,
)

KAPPA = 0.50
PRODUCTION = 'Production'
COMPLIANT = 'Illustrative compliant'
FEASIBILITY_TOL = 1e-7  # numerical tolerance of the existing mandate solver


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


def build_compliant_policy_example(inputs) -> dict:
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
        book = solve_mandate(covar=covar, cmas=mu_excess, benchmark_weights=benchmark)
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


def write_compliant_policy_outputs(result: dict, output_dir: Path = es.FRAGMENTS_PATH) -> None:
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
    json_path = output_dir / 'compliant_policy_2026q2.json'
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
        f"% Generated by replication/run_compliant_policy.py; frozen {result['snapshot']} snapshot.",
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
        r'factor shocks with admitted alpha unchanged. Returns are expected annual arithmetic returns.',
        r'\end{table}',
    ])
    es.write_fragment(lines=lines, file_name='exhibit_compliant_policy.tex', local_path=output_dir)
    print(f'Numeric policy report written: {json_path}')


if __name__ == '__main__':
    example = build_compliant_policy_example(inputs=load_paper_inputs())
    write_compliant_policy_outputs(result=example)
    print(example['statistics'].to_string())
    print('All three admission caps and all mandate feasibility checks passed.')
