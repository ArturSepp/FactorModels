"""
Provider exhibits on a common risk model.

Two input layers, because only the survey consensus can be redistributed.

PUBLIC LAYER — the Consensus provider. horizon_consensus_2026 maps the Horizon
Actuarial 2026 survey averages (printed 10-year ARITHMETIC nominal total returns
for a USD investor, Exhibit 17) onto the paper universe. Every sleeve carries a
source flag: PUBLISHED where the survey line matches the sleeve in kind,
CONVERTED where a proxy mapping applies judgment, HELD_AT_MATF where the survey
has no line and the sleeve is held at the MATF value with no cross-provider tilt.
This script produces:
  the Consensus column of tab:provider_saa      mandate solve on the Consensus
      excess vector (total minus r_f), held-at-MATF sleeves at the MATF value.
  the Consensus row of tab:provider_decomposition: implied lambda_gls against the MATF calibration, the
      orthogonal content s^2_h, the provider-specific systematic content s^2_K,
      and the unconstrained model-implied tangency Sharpe sqrt(s^2_K + s^2_h).

Mapping caveats, enforced here. One developed-ex-US survey line spans four
equity sleeves and one emerging line spans both EM sleeves, so PER-SLEEVE
statements are undefined for the converted lines: the decomposition aggregates
those groups before printing anything. The common decomposition subset excludes
Insurance-Linked because the Consensus has no line; provider-specific held values
remain on that common subset at MATF and carry no provider tilt.

LOCAL LICENSED LAYER, live where providers.csv is available — the anonymised A-D provider
vectors. The loader below reads the fixed schema (provider, sleeve,
total_cma_arith, source, survey_category, vintage, note) and retains a clear
public-checkout gate when the ignored licensed file is absent. The A-D columns
of tab:provider_saa, the A-D rows of the decomposition table, and both frontier PNGs
(provider_frontier_with_alts.PNG, provider_frontier_wo_alts.PNG) build from the
same functions.

Units: provider CMAs arrive as arithmetic TOTAL returns, decimal per annum; the
solve runs on excess returns (total minus r_f) per the adopted convention, and
the reporting layer adds r_f back. The decomposition frame carries implied premia
in basis points (lambda_<factor>_bp); tab:provider_decomposition prints them in percent.
tab:provider_saa also prints the benchmark priced at each column's own forecast
(build_benchmark_returns), which separates the forecast level from the optimized tilt.
Main entry point: run_local_test(local_test).

Does not belong here: the GLS mathematics (governed_cma_projection and
consensus_decomposition) and the MATF-only mandate exhibits.
"""
# packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple
# qis / project
import exhibit_style as es
from local_path import load_cma_data, get_snapshot_path
from production_channels import mean_adjustment, scenario_change
from governed_cma_projection import (SNAPSHOT,
                                     load_paper_inputs,
                                     compute_sharpe_accounting)
from consensus_decomposition import decompose_on_subset
from horizon_consensus_2026 import build_consensus_provider, SURVEY_ADVISORS
from run_optimisation import (MANDATE, build_moments, get_benchmark, solve_mandate,
                             report_portfolio)

_cma_data = load_cma_data()

PROVIDERS_FILE = 'providers.csv'
PROVIDERS_SCHEMA = ['provider', 'sleeve', 'total_cma_arith', 'source', 'survey_category',
                    'vintage', 'note']
PROVIDER_LABELS = list('ABCD')
PROVIDER_SOURCES = {'published', 'converted', 'held_at_matf'}
MATF_LABEL = 'MATF'
WITH_ALTS_FAMILY = ['Income with Alts', 'Low with Alts', 'Balanced with Alts', 'Growth with Alts']
WO_ALTS_FAMILY = ['Income w/o Alts', 'Low w/o Alts', 'Balanced w/o Alts', 'Growth w/o Alts']

# converted survey lines that span several sleeves: per-sleeve statements are undefined,
# so the decomposition aggregates each group before printing
CONVERTED_GROUPS: Dict[str, List[str]] = {
    'Developed ex-US equity (one survey line, four sleeves)':
        ['MSDEXKSN Index', 'NDDLUK Index', 'NDDLSZ Index', 'NDDLJN Index'],
    'Emerging equity (one survey line, two sleeves)':
        ['M1APJ Index', 'M1EFZ Index'],
}
R2_CONSENSUS_SR2_ALPHA = 0.092          # custom-cut parity reference on the 17-sleeve subset


def load_provider_vectors(snapshots_path: Optional[Path] = None,
                          snapshot: str = SNAPSHOT) -> pd.DataFrame:
    """the anonymised A-D provider vectors; raises with a clear gate message when absent."""
    root = get_snapshot_path(snapshot).parent if snapshots_path is None else Path(snapshots_path)
    file_path = root / snapshot / PROVIDERS_FILE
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
    expected_sleeves = set(_cma_data.get_universe().index)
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


def build_consensus_column(inputs, mandate: str = MANDATE) -> Dict[str, pd.Series]:
    """the Consensus column of tab:provider_saa beside the MATF column, same design."""
    consensus = build_consensus_provider()
    held = list(consensus.index[consensus['source'] == 'held_at_matf'])
    covar, mu_matf, rf_rate = build_moments(inputs=inputs)
    mu_consensus = build_provider_excess_vector(inputs=inputs,
                                                provider_totals=consensus['total_cma_arith'],
                                                held_at_matf=held)
    benchmark = get_benchmark(inputs=inputs, mandate=mandate)

    books, stats = {'Benchmark': benchmark}, {}
    for label, cmas in ((MATF_LABEL, mu_matf), (_cma_data.CONSENSUS_LABEL, mu_consensus)):
        book = solve_mandate(covar=covar, cmas=cmas, benchmark_weights=benchmark)
        books[label] = book
        stats[label] = report_portfolio(weights=book, covar=covar, cmas=cmas, rf_rate=rf_rate,
                                        inputs=inputs, benchmark_weights=benchmark)
    return {'weights': pd.DataFrame(books), 'stats': pd.DataFrame(stats),
            'excess_vectors': pd.DataFrame({MATF_LABEL: mu_matf,
                                            _cma_data.CONSENSUS_LABEL: mu_consensus}),
            'held_at_matf': pd.Series(held, name='held_at_matf')}


def build_all_provider_columns(inputs,
                               providers: pd.DataFrame,
                               mandate: str = MANDATE,
                               ) -> Dict[str, pd.DataFrame]:
    """Benchmark, MATF, A--D and Consensus columns under one mandate design."""
    consensus = build_consensus_column(inputs=inputs, mandate=mandate)
    weights = consensus['weights'].copy()
    stats = consensus['stats'].copy()
    excess_vectors = consensus['excess_vectors'].copy()
    covar, _, rf_rate = build_moments(inputs=inputs)
    benchmark = get_benchmark(inputs=inputs, mandate=mandate)

    for provider in PROVIDER_LABELS:
        block = providers.loc[providers['provider'] == provider].set_index('sleeve')
        held = list(block.index[block['source'] == 'held_at_matf'])
        excess = build_provider_excess_vector(
            inputs=inputs, provider_totals=block['total_cma_arith'], held_at_matf=held)
        book = solve_mandate(covar=covar, cmas=excess, benchmark_weights=benchmark)
        weights[provider] = book
        stats[provider] = report_portfolio(
            weights=book, covar=covar, cmas=excess, rf_rate=rf_rate,
            inputs=inputs, benchmark_weights=benchmark)
        excess_vectors[provider] = excess

    ordered_weights = ['Benchmark', MATF_LABEL, *PROVIDER_LABELS, _cma_data.CONSENSUS_LABEL]
    ordered_stats = [MATF_LABEL, *PROVIDER_LABELS, _cma_data.CONSENSUS_LABEL]
    ordered_vectors = [MATF_LABEL, *PROVIDER_LABELS, _cma_data.CONSENSUS_LABEL]
    return {'weights': weights[ordered_weights], 'stats': stats[ordered_stats],
            'excess_vectors': excess_vectors[ordered_vectors],
            'held_at_matf': consensus['held_at_matf']}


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


def build_provider_frontier_data(inputs,
                                 providers: pd.DataFrame,
                                 mandates: List[str],
                                 ) -> Dict[str, pd.DataFrame]:
    """Portfolio statistics per mandate for MATF, A--D and Consensus."""
    return {mandate: build_all_provider_columns(
        inputs=inputs, providers=providers, mandate=mandate)['stats']
        for mandate in mandates}


def build_provider_decomposition(inputs,
                                 excess_vectors: pd.DataFrame,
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
    resid_vol = inputs.assets.loc[tickers, 'resid_vol']
    subset_inputs = replace(inputs, assets=inputs.assets.loc[tickers], betas=betas)

    rows, deviations = {}, {}
    for provider in excess_vectors.columns:
        decomposition = decompose_on_subset(mu_excess=excess_vectors.loc[tickers, provider],
                                            betas=betas, resid_vol=resid_vol)
        lam_gls = decomposition.attrs['lambda_gls']
        s2_h = decomposition.attrs['sr2_alpha']
        provider_inputs = replace(subset_inputs, factor_premia=lam_gls)
        attainable = float(compute_sharpe_accounting(inputs=provider_inputs)['attainable'])
        rows[provider] = {**{f"lambda_{es.factor_label(f)}_bp": 1e4 * lam_gls[f]
                             for f in betas.columns},
                          's2_h': s2_h,
                          's2_K': attainable,
                          'implied_tangency_sharpe': float(np.sqrt(attainable + s2_h))}
        deviations[provider] = decomposition['unattributed']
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


def plot_provider_frontier(stats_by_mandate: Dict[str, pd.DataFrame],
                           scenario_band: Optional[pd.DataFrame] = None,
                           figsize: Tuple[float, float] = (6.4, 3.8),
                           ) -> plt.Figure:
    """providers on the mandate frontier, with the MATF scenario band shaded where supplied."""
    fig, ax = plt.subplots(figsize=figsize)
    providers = list(next(iter(stats_by_mandate.values())).columns)
    colors = [es.BLUE, es.ORANGE, es.GREEN, es.DARK_RED, es.LIGHT_BLUE, es.GRAY]
    if scenario_band is not None:
        ax.fill_between(1e2 * scenario_band['vol'],
                        1e2 * scenario_band['stress_total'],
                        1e2 * scenario_band['upside_total'],
                        color=es.BLUE, alpha=0.10, zorder=1,
                        label='MATF 2022-stress to 2023-upside band')
    for color, provider in zip(colors, providers):
        vols = [1e2 * float(stats_by_mandate[m].loc['vol', provider])
                for m in stats_by_mandate]
        totals = [1e2 * float(stats_by_mandate[m].loc['total_return', provider])
                  for m in stats_by_mandate]
        display_label = 'Consensus (Horizon 2026)' if provider == 'Consensus' else provider
        ax.plot(vols, totals, color=color, lw=2.0, marker='o', ms=6.0, zorder=4,
                label=display_label)
    ax.set_xlabel('Book volatility (% p.a.)', fontsize=10.0)
    ax.set_ylabel('Expected total return (% p.a.)', fontsize=10.0)
    es.style_axis(ax=ax, grid_axis='both', fontsize=9.0)
    ax.legend(fontsize=8.8, loc='upper left', frameon=False)
    fig.tight_layout()
    return fig


def build_scenario_band(inputs, mandates: List[str]) -> pd.DataFrame:
    """the MATF base-optimized books repriced under both scenarios, one row per mandate."""
    assets = inputs.assets
    covar, mu_matf, rf_rate = build_moments(inputs=inputs)
    rows = {}
    for mandate in mandates:
        benchmark = get_benchmark(inputs=inputs, mandate=mandate)
        book = solve_mandate(covar=covar, cmas=mu_matf, benchmark_weights=benchmark)
        row = {'vol': float(np.sqrt(book @ covar.values @ book))}
        for scenario in ('stress', 'upside'):
            bump = inputs.factor_premia_scenarios[scenario]
            repriced = mu_matf + scenario_change(inputs, scenario).to_numpy()
            row[f"{scenario}_total"] = float(repriced @ book) + rf_rate
        rows[mandate] = row
    return pd.DataFrame(rows).T


def run_provider_exhibits(snapshot: str = SNAPSHOT,
                          save_outputs: bool = True,
                          ) -> Dict[str, pd.DataFrame]:
    """Build the complete provider family where the ignored A--D vectors are available."""
    inputs = load_paper_inputs(snapshot=snapshot)
    print('=' * 78)
    print(f"Provider comparison, cut {snapshot}")
    print('=' * 78)

    providers_path = get_snapshot_path(snapshot) / PROVIDERS_FILE
    if providers_path.exists():
        providers = load_provider_vectors(snapshot=snapshot)
        print(f"\nproviders.csv present: {providers['provider'].nunique()} anonymized providers, "
              f"{len(providers)} rows")
        print(providers.groupby(['provider', 'source']).size().unstack(fill_value=0).to_string())
        columns = build_all_provider_columns(inputs=inputs, providers=providers)
    else:
        print(f"\nA-D GATE: providers.csv absent at {str(providers_path)!r}; "
              "the public checkout builds the MATF and Consensus columns only")
        providers = None
        columns = build_consensus_column(inputs=inputs)

    held = list(columns['held_at_matf'])
    print(f"\nheld at MATF (no survey line): "
          f"{[inputs.assets.loc[t, 'sleeve'] for t in held]}")
    print('\n--- tab:provider_saa Panel A, optimal weights (%) ---')
    panel_a = 1e2 * columns['weights']
    panel_a.index = inputs.assets['sleeve']
    print(panel_a.round(1).to_string())
    print('\n--- tab:provider_saa Panel B, portfolio statistics ---')
    print(columns['stats'].round(4).to_string())
    benchmark_returns = build_benchmark_returns(inputs=inputs,
                                                benchmark_weights=columns['weights']['Benchmark'],
                                                excess_vectors=columns['excess_vectors'])
    print('\n--- tab:provider_saa, benchmark priced at each forecast (total return) ---')
    print(benchmark_returns.round(6).to_string())

    decomposition = build_provider_decomposition(inputs=inputs,
                                                 excess_vectors=columns['excess_vectors'],
                                                 held_at_matf=held)
    print(f"\n--- tab:provider_decomposition (NEW), "
          f"{decomposition.attrs['n_sleeves']}-sleeve subset ---")
    print(decomposition.round(4).to_string())
    consensus_s2h = float(decomposition.loc[_cma_data.CONSENSUS_LABEL, 's2_h'])
    print(f"\nparity: Consensus orthogonal claim s2_h = {consensus_s2h:.3f} "
          f"(reference {R2_CONSENSUS_SR2_ALPHA:.3f})")
    if snapshot == '2026q2_custom' and round(consensus_s2h, 3) != R2_CONSENSUS_SR2_ALPHA:
        raise ValueError(f"Consensus SR2_alpha off parity, got {consensus_s2h!r}")

    grouped = build_unattributed_by_group(inputs=inputs,
                                         deviations=decomposition.attrs['deviations'],
                                         provider=_cma_data.CONSENSUS_LABEL)
    print('\n--- Consensus unattributed return by reportable unit ---')
    print(grouped.round(1).to_string())

    frontier_with = frontier_wo = None
    if providers is not None:
        frontier_with = build_provider_frontier_data(
            inputs=inputs, providers=providers, mandates=WITH_ALTS_FAMILY)
        frontier_wo = build_provider_frontier_data(
            inputs=inputs, providers=providers, mandates=WO_ALTS_FAMILY)
        balanced = columns['stats'].loc[
            ['total_return', 'vol', 'excess_sharpe', 'tracking_error']]
        print('\n--- Balanced provider statistics used by the recut ---')
        print(balanced.round(4).to_string())

    if save_outputs:
        write_provider_decomposition_tex(decomposition=decomposition, grouped=grouped,
                                         inputs=inputs)
        write_provider_saa_tex(weights=columns['weights'], stats=columns['stats'],
                               inputs=inputs, excess_vectors=columns['excess_vectors'])
        if providers is not None:
            band_with = build_scenario_band(inputs=inputs, mandates=WITH_ALTS_FAMILY)
            band_wo = build_scenario_band(inputs=inputs, mandates=WO_ALTS_FAMILY)
            es.save_figure(plot_provider_frontier(
                stats_by_mandate=frontier_with, scenario_band=band_with),
                'provider_frontier_with_alts.PNG')
            es.save_figure(plot_provider_frontier(
                stats_by_mandate=frontier_wo, scenario_band=band_wo),
                'provider_frontier_wo_alts.PNG')
    return {'weights': columns['weights'], 'stats': columns['stats'],
            'decomposition': decomposition, 'grouped': grouped,
            'frontier_with': frontier_with, 'frontier_wo': frontier_wo}


def write_provider_saa_tex(weights: pd.DataFrame,
                           stats: pd.DataFrame,
                           inputs,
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
        f"% Source: replication/run_provider_exhibits.py on cma_data snapshot {inputs.tag}.",
        '% Consensus = Horizon Actuarial 2026 survey averages via horizon_consensus_2026',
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
    return es.write_fragment(lines=lines, file_name=file_name)


def write_provider_decomposition_tex(decomposition: pd.DataFrame,
                                     grouped: pd.DataFrame,
                                     inputs,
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
        f"% Source: replication/run_provider_exhibits.py on cma_data snapshot {inputs.tag}.",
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
    return es.write_fragment(lines=lines, file_name=file_name)


class LocalTests(str, Enum):
    ALL_EXHIBITS = 'all_exhibits'
    DECOMPOSITION_ONLY = 'decomposition_only'


def run_local_test(local_test: LocalTests) -> None:
    """Run local tests for development and debugging purposes."""
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 500)
    pd.set_option('display.width', 300)

    if local_test == LocalTests.ALL_EXHIBITS:
        run_provider_exhibits()

    elif local_test == LocalTests.DECOMPOSITION_ONLY:
        inputs = load_paper_inputs()
        consensus = build_consensus_column(inputs=inputs)
        print(build_provider_decomposition(
            inputs=inputs, excess_vectors=consensus['excess_vectors'],
            held_at_matf=list(consensus['held_at_matf'])).round(4).to_string())

    else:
        raise NotImplementedError(f"{local_test}")


if __name__ == '__main__':
    run_local_test(local_test=LocalTests.ALL_EXHIBITS)
