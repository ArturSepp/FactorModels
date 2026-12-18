"""Horizon mapping, comparable forecasts, and Exhibits 1 and 2."""
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from . import style as es
from .inputs import PUBLIC, load_cma_data
from .policy import (build_moments, get_benchmark, solve_mandate, report_portfolio,
                     compute_sharpe_accounting)

SURVEY_ADVISORS = load_cma_data().consensus.ADVISORS_2026
PROVIDERS_FILE = 'providers.csv'
PROVIDERS_SCHEMA = ['provider', 'sleeve', 'total_cma_arith', 'source', 'survey_category',
                    'vintage', 'note']
PROVIDER_LABELS = list('ABCD')
PROVIDER_SOURCES = {'published', 'converted', 'held_at_matf'}
# converted survey lines that span several sleeves: per-sleeve statements are undefined,
# so the decomposition aggregates each group before printing
CONVERTED_GROUPS: Dict[str, List[str]] = {
    'Developed ex-US equity (one survey line, four sleeves)':
        ['MSDEXKSN Index', 'NDDLUK Index', 'NDDLSZ Index', 'NDDLJN Index'],
    'Emerging equity (one survey line, two sleeves)':
        ['M1APJ Index', 'M1EFZ Index'],
}


def load_provider_vectors(snapshot_path: Path) -> pd.DataFrame:
    """Read only the explicitly selected set of licensed provider vectors."""
    file_path = snapshot_path / PROVIDERS_FILE
    if not file_path.exists():
        raise ValueError(
            f"providers.csv absent at {str(file_path)!r}. The provider vectors A to D are "
            f"licensed inputs and are not distributed; the public snapshot builds the MATF and "
            f"Consensus forecasts only. Provider data is never fabricated here. Expected schema: "
            f"{PROVIDERS_SCHEMA}.")
    providers = pd.read_csv(file_path)
    missing = [c for c in PROVIDERS_SCHEMA if c not in providers.columns]
    if missing:
        raise ValueError(f"providers.csv schema mismatch, missing {missing!r}")
    providers = providers[PROVIDERS_SCHEMA].copy()
    providers['provider'] = providers['provider'].astype(str)
    providers['sleeve'] = providers['sleeve'].astype(str)
    if providers[['provider', 'sleeve']].duplicated().any():
        raise ValueError("providers.csv carries duplicate provider/sleeve rows")
    if set(providers['provider']) != set(PROVIDER_LABELS):
        raise ValueError(f"providers.csv must use anonymized labels A-D only, got "
                         f"{sorted(providers['provider'].unique())!r}")
    expected_sleeves = set(load_cma_data().get_universe().index)
    for provider, block in providers.groupby('provider'):
        if set(block['sleeve']) != expected_sleeves:
            missing_sleeves = sorted(expected_sleeves.difference(block['sleeve']))
            extra_sleeves = sorted(set(block['sleeve']).difference(expected_sleeves))
            raise ValueError(f"provider {provider!r} is not a complete paper-universe vector: "
                             f"missing={missing_sleeves!r}, extra={extra_sleeves!r}")
    unknown_sources = set(providers['source']) - PROVIDER_SOURCES
    if unknown_sources:
        raise ValueError(f"providers.csv carries unknown source flags {sorted(unknown_sources)!r}")
    providers['total_cma_arith'] = pd.to_numeric(providers['total_cma_arith'], errors='raise')
    if providers['total_cma_arith'].isna().any():
        raise ValueError("providers.csv carries missing total_cma_arith values")
    return providers


def build_provider_excess_vector(inputs,
                                 provider_totals: pd.Series,       # arithmetic TOTAL, decimal p.a.
                                 held_at_matf: List[str],
                                 ) -> pd.Series:
    """one provider's excess CMA vector, held-at-MATF sleeves carried at the MATF value."""
    assets = inputs.assets
    rf_rate = float(assets['rf_rate'].iloc[0])
    matf_excess = assets['factor_excess_cma'] + assets['w_paper'] * assets['alpha']
    excess = (provider_totals.reindex(assets.index) - rf_rate)
    excess.loc[held_at_matf] = matf_excess.loc[held_at_matf]
    if excess.isna().any():
        raise ValueError(f"provider vector incomplete for "
                         f"{list(excess[excess.isna()].index)!r}; either publish a value or "
                         f"list the sleeve as held at MATF")
    return excess.rename('provider_excess')


def build_benchmark_returns(inputs,
                            benchmark_weights: pd.Series,
                            excess_vectors: pd.DataFrame,      # one excess CMA vector per forecast
                            ) -> pd.Series:
    """total expected return of the benchmark priced at each forecast's own excess CMA vector."""
    rf_rate = float(inputs.assets['rf_rate'].iloc[0])
    aligned = excess_vectors.reindex(benchmark_weights.index)
    if aligned.isna().any().any():
        raise ValueError(f"excess vectors do not cover the benchmark sleeves, got "
                         f"{list(aligned.index[aligned.isna().any(axis=1)])!r}")
    return (aligned.T @ benchmark_weights + rf_rate).rename('benchmark_total_return')


def build_provider_decomposition(inputs,
                                 audits: dict,
                                 held_at_matf: List[str],
                                 ) -> pd.DataFrame:
    """one row per provider: implied lambda_gls, orthogonal claim, implied tangency Sharpe.

    Held-at-MATF sleeves are excluded, so every provider is decomposed on the
    same published-plus-converted subset and the rows are like-for-like. The
    unchanged forecast is decomposed into its implied GLS premia and its
    orthogonal residual. Both contributions use this same subset: s2_K is
    evaluated at the provider's implied premia, not the calibration premia.
    Thus sqrt(s2_K + s2_h) is the true unconstrained model-implied excess
    tangency Sharpe. The shared covariance is fixed; implied premia vary.
    """
    tickers = [t for t in inputs.assets.index if t not in held_at_matf]
    betas = inputs.betas.loc[tickers]
    subset_inputs = replace(inputs, assets=inputs.assets.loc[tickers], betas=betas)

    rows, deviations = {}, {}
    for provider, diagnostic in audits.items():
        lam_gls = diagnostic.factors["implied_premium"].loc[betas.columns]
        s2_h = diagnostic.summary["residual_sharpe2"]
        provider_inputs = replace(subset_inputs, factor_premia=lam_gls)
        attainable = float(compute_sharpe_accounting(inputs=provider_inputs)['attainable'])
        rows[provider] = {**{f"lambda_{es.factor_label(f)}_bp": 1e4 * lam_gls[f]
                             for f in betas.columns},
                          's2_h': s2_h,
                          's2_K': attainable,
                          'implied_tangency_sharpe': float(np.sqrt(attainable + s2_h))}
        deviations[provider] = diagnostic.assets['residual'].loc[tickers]
    table = pd.DataFrame(rows).T
    table.attrs['n_sleeves'] = len(tickers)
    table.attrs['excluded'] = list(held_at_matf)
    table.attrs['deviations'] = pd.DataFrame(deviations)
    return table


def build_unattributed_by_group(inputs,
                               deviations: pd.DataFrame,
                               provider: str,
                               ) -> pd.DataFrame:
    """unattributed return per reportable unit: single sleeves, plus aggregates for converted groups.

    The converted survey lines span several sleeves, so a per-sleeve number
    there would be an artefact of the mapping. Those sleeves are aggregated by
    residual-variance weights (the metric the claim is measured in) before
    printing.
    """
    assets = inputs.assets
    grouped_tickers = {t for group in CONVERTED_GROUPS.values() for t in group}
    rows = {}
    for ticker in deviations.index:
        if ticker in grouped_tickers:
            continue
        rows[assets.loc[ticker, 'sleeve']] = {
            'unattributed_bp': 1e4 * float(deviations.loc[ticker, provider]),
            'unattributed_ir': float(deviations.loc[ticker, provider]
                                     / assets.loc[ticker, 'resid_vol']),
            'reportable': 'sleeve'}
    for label, group in CONVERTED_GROUPS.items():
        present = [t for t in group if t in deviations.index]
        if not present:
            continue
        weights = 1.0 / assets.loc[present, 'resid_vol'] ** 2
        weights = weights / weights.sum()
        aggregate = float((deviations.loc[present, provider] * weights).sum())
        rows[label] = {'unattributed_bp': 1e4 * aggregate,
                       'unattributed_ir': float(np.sqrt(
                           ((deviations.loc[present, provider]
                             / assets.loc[present, 'resid_vol']) ** 2).sum())),
                       'reportable': 'aggregate only'}
    return pd.DataFrame(rows).T.sort_values('unattributed_bp')


def write_provider_saa_tex(weights: pd.DataFrame,
                           stats: pd.DataFrame,
                           inputs,
                           output_dir: Path,
                           file_name: str = 'exhibit_provider_saa.tex',
                           excess_vectors: Optional[pd.DataFrame] = None,   # per-forecast excess CMAs
                           ) -> Path:
    """the complete tab:provider_saa body, or the public-checkout partial body.

    With excess_vectors given, Panel B gains the benchmark priced at each column's own
    forecast. The Bench column of that row uses the MATF-CMAs, as the other Bench entries do.
    """
    sleeves = inputs.assets['sleeve']
    bonds = inputs.assets.index[inputs.assets['asset_class'] == 'Bonds']
    columns = list(weights.columns)
    n_columns = len(columns)
    span = n_columns + 1
    display = {'Benchmark': 'Bench', 'Consensus': 'Cons.'}
    header = ' & '.join(f"\\textbf{{{display.get(column, column)}}}" for column in columns)
    covar, mu_matf, rf_rate = build_moments(inputs=inputs)
    benchmark_stats = report_portfolio(
        weights=weights['Benchmark'], covar=covar, cmas=mu_matf, rf_rate=rf_rate,
        inputs=inputs, benchmark_weights=weights['Benchmark'])
    benchmark_returns = None if excess_vectors is None else build_benchmark_returns(
        inputs=inputs, benchmark_weights=weights['Benchmark'], excess_vectors=excess_vectors)
    lines = [
        '% ===== tab:provider_saa — generated provider columns =====',
        f"% Source: replication/run_replication.py on cma_data snapshot {inputs.tag}.",
        '% Consensus = Horizon Actuarial 2026 survey averages via the survey mapping',
        '%   (printed 10Y ARITHMETIC nominal total returns, USD investor, Exhibit 17).',
        '% Insurance-Linked has no survey line and is held at the MATF value, so it carries',
        '%   no cross-provider tilt.',
        '% Provider labels are neutral A-D only; the name map remains outside this package.',
        '% The Bench column uses the MATF-CMAs; these entries are forecast-dependent.',
        "% Benchmark expected return prices the benchmark weights at each column's own forecast.",
        '',
        f"\t\t\t\\begin{{tabular}}{{l {'r' * n_columns}}}",
        r"				\toprule",
        f"\t\t\t\t& {header} \\\\",
        r"				\midrule",
        f"\t\t\t\t\\multicolumn{{{span}}}{{l}}"
        "{\\textit{Panel A: optimal weights (\\%)}} \\\\",
    ]
    bond_row = 1e2 * weights.loc[bonds].sum()
    lines.append("\t\t\t\tFixed income (5 sleeves)  & "
                 + " & ".join(f"{bond_row[column]:.1f}" for column in columns) + " \\\\")
    for ticker in inputs.assets.index:
        if ticker in bonds:
            continue
        row = 1e2 * weights.loc[ticker]
        lines.append(f"\t\t\t\t{es.tex_escape(sleeves[ticker]):<25s} & "
                     + " & ".join(f"{row[column]:.1f}" for column in columns) + " \\\\")
    lines.append(r"				\midrule")
    lines.append(f"\t\t\t\t\\multicolumn{{{span}}}{{l}}"
                 "{\\textit{Panel B: portfolio statistics}} \\\\")
    for label, key, scale, decimals in (('Expected total return (\\%)', 'total_return', 1e2, 2),
                                        ('Volatility (\\%)', 'vol', 1e2, 2),
                                        ('Excess Sharpe ratio', 'excess_sharpe', 1.0, 2),
                                        ('Tracking error (\\%)', 'tracking_error', 1e2, 2)):
        values = []
        for column in columns:
            value = benchmark_stats[key] if column == 'Benchmark' else stats.loc[key, column]
            values.append(f"{scale * float(value):.{decimals}f}")
        lines.append(f"\t\t\t\t{label:<27s} & " + " & ".join(values) + " \\\\")
        if key == 'total_return' and benchmark_returns is not None:
            benchmark_label = 'Benchmark expected return (\\%)'
            values = [f"{1e2 * float(benchmark_stats['total_return'] if column == 'Benchmark' else benchmark_returns[column]):.2f}"
                      for column in columns]
            lines.append(f"\t\t\t\t{benchmark_label:<27s} & " + " & ".join(values) + " \\\\")
    lines.append(r"				\bottomrule")
    lines.append(r"			\end{tabular}")
    return es.write_fragment(lines=lines, file_name=file_name, local_path=output_dir)


def write_provider_decomposition_tex(decomposition: pd.DataFrame,
                                     grouped: pd.DataFrame,
                                     inputs,
                                     output_dir: Path,
                                     file_name: str = 'exhibit_provider_decomposition.tex',
                                     ) -> Path:
    """tab:provider_decomposition.

    Implied premia print in percent with two decimals; the frame carries basis points.
    """
    largest = grouped.loc[grouped['unattributed_bp'].abs().sort_values(ascending=False).index[:3]]
    premium_factors = ['Equity', 'Rates'] + [
        factor for factor in inputs.betas.columns if factor.startswith('Credit')]
    if 'Private Equity' in inputs.betas.columns:
        premium_factors.append('Private Equity')
    premium_labels = {'Equity': 'Eq', 'Rates': 'Rates', 'Credit': 'Credit',
                      'Credit IG US': 'IG', 'Credit HY US': 'HY', 'Credit IG': 'IG',
                      'Credit HY': 'HY', 'Credit EM': 'EM', 'Private Equity': 'PE'}
    premium_header = ' & '.join(
        rf'$\lambda_{{{premium_labels[factor]}}}$' for factor in premium_factors)
    n_shown, n_factors = len(premium_factors), len(inputs.betas.columns)
    score_low, score_high = float(decomposition['s2_h'].min()), float(decomposition['s2_h'].max())
    if (n_shown, n_factors) == (6, 11) and 'Private Equity' in premium_factors:
        shown_note = ('The exhibit shows six of the eleven implied premia, those of the five '
                      'fundamental factors and Private Equity. '
                      r'Exhibit~\ref*{S-tab:interval_half_widths} of the Online Supplement reports the '
                      'precision of all eleven. ')
    else:
        shown_note = f"The exhibit shows {n_shown} of the {n_factors} implied premia. "
    lines = [
        '% ===== EXHIBIT: tab:provider_decomposition =====',
        f"% Source: replication/run_replication.py on cma_data snapshot {inputs.tag}.",
        f"% Subset: {decomposition.attrs['n_sleeves']} published-plus-converted sleeves;",
        f"%   common held-at-MATF sleeves excluded ({decomposition.attrs['excluded']}).",
        '% Provider labels are neutral A-D only; squared-Sharpe quantities print as decimals (.2f).',
        '% Implied premia print in percent p.a. (.2f).',
        '',
        r"\begin{table}[H]",
        r"	\captionof{table}{Residual Scores Range from " + f"{score_low:.2f} to {score_high:.2f}"
        + r" on One Loading Matrix}\label{tab:provider_decomposition}\vspace*{-0.5\baselineskip}",
        r"	\begin{center}",
        r"		\footnotesize",
        r"		\begin{adjustbox}{max width=\textwidth}",
        '\t\t\\begin{tabular}{l ' + 'r' * (len(premium_factors) + 3) + '}',
        r"			\toprule",
        '\t\t\t\\textbf{Provider} & ' + premium_header + ' '
        r"& $S^2_h$ & $S^2_{sys}(\boldsymbol\lambda_{gls})$ & \textbf{Unconstrained Sharpe} \\",
        '\t\t\t& ' + ' & '.join(['(\\%)'] * len(premium_factors))
        + r" & & & $\sqrt{S^2_{sys}(\boldsymbol\lambda_{gls}) + S^2_h}$ \\",
        r"			\midrule",
    ]
    for provider, row in decomposition.iterrows():
        display = {'Consensus': f'Consensus ({SURVEY_ADVISORS} advisors)'}.get(str(provider), str(provider))
        lines.append(f"\t\t\t{es.tex_escape(display):<24s} & "
                     + ' & '.join(es.tex_number(f"{1e-2 * row[f'lambda_{factor}_bp']:.2f}")   # bp to percent
                                  for factor in premium_factors)
                     + f" & {row['s2_h']:.2f} & "
                     f"{row['s2_K']:.2f} & "
                     f"{row['implied_tangency_sharpe']:.2f} \\\\")
    lines.append(r"			\bottomrule")
    lines.append(r"		\end{tabular}")
    lines.append(r"		\end{adjustbox}")
    lines.append(r"	\end{center}")
    lines.append(r"\small")
    lines.append(
        r"NOTES: 2026 MATF-CMA, USD, "
        f"{decomposition.attrs['n_sleeves']}"
        r" sleeves. Each provider's excess-CMA vector is regressed on the common loading matrix "
        r"in the $\boldsymbol D^{-1}$ metric, giving the implied factor premia "
        r"$\boldsymbol\lambda_{gls}$ and the residual alpha $\boldsymbol h$, whose squared "
        r"Sharpe ratio is the residual score $S^2_h$. " + shown_note
        + r"The column $S^2_{sys}(\boldsymbol\lambda_{gls})$ is the achievable "
        r"squared Sharpe of that row's implied premia on the same subset. It varies "
        r"by provider even though the risk model is fixed. The last column is the "
        r"unconstrained excess tangency Sharpe implied by the forecast and the common covariance, "
        r"$\sqrt{\boldsymbol m^\intercal\boldsymbol\Sigma^{-1}\boldsymbol m}$, before the mandate "
        r"constraints. Provider "
        r"lines absent from a source are held at MATF. The common decomposition subset "
        r"excludes Insurance-Linked, for which the Consensus has no line. Section~A of the Online "
        r"Supplement derives the projection.")
    lines.append(r"\end{table}")
    lines.append('%')
    lines.append('% Largest unattributed units for the 2.2 prose (aggregate-only where the survey')
    lines.append('% line spans several sleeves):')
    for unit, row in largest.iterrows():
        lines.append(f"%   {unit}: {row['unattributed_bp']:+.0f} bp ({row['reportable']})")
    return es.write_fragment(lines=lines, file_name=file_name, local_path=output_dir)


def forecasts(inputs, licensed_path):
    """Build the forecast matrix once, including held-at-MATF sleeves for allocation."""
    consensus = load_cma_data().consensus.build_paper_consensus_2026(PUBLIC)
    held = list(consensus.index[consensus.source.eq("held_at_matf")])
    vectors = {"MATF": build_moments(inputs)[1]}
    if licensed_path is not None:
        providers = load_provider_vectors(licensed_path)
        for name in PROVIDER_LABELS:
            block = providers.loc[providers.provider == name].set_index("sleeve")
            omitted = list(block.index[block.source.eq("held_at_matf")])
            vectors[name] = build_provider_excess_vector(inputs, block.total_cma_arith, omitted)
    vectors["Consensus"] = build_provider_excess_vector(inputs, consensus.total_cma_arith, held)
    return pd.DataFrame(vectors), held


def allocation(inputs, vectors, solver, folder):
    """Optimise each forecast against the same mandate and report its own return."""
    covar, _, cash = build_moments(inputs)
    benchmark = get_benchmark(inputs)
    books, stats = {"Benchmark": benchmark}, {}
    for name, forecast in vectors.items():
        weights = solve_mandate(covar, forecast, benchmark, solver=solver)
        books[name] = weights
        stats[name] = report_portfolio(weights, covar, forecast, cash, inputs, benchmark)
    weights, statistics = pd.DataFrame(books), pd.DataFrame(stats)
    write_provider_saa_tex(weights, statistics, inputs, folder, excess_vectors=vectors)
    return {"weights": weights, "statistics": statistics}


def decomposition(inputs, audits, held, folder):
    """Decompose all forecasts on the same common subset."""
    table = build_provider_decomposition(inputs, audits, held)
    grouped = build_unattributed_by_group(inputs, table.attrs["deviations"], "Consensus")
    write_provider_decomposition_tex(table, grouped, inputs, folder)
    return {"decomposition": table}
