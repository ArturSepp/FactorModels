"""
Factor-history exhibits from the frozen factor NAV panel.

Builds the three exhibits that read the realized factor record.
The NAVs are EXCESS-return NAVs (base 100), so every statistic below is an
excess-return statistic and Sharpe ratios carry rf = 0 by construction:

  risk_factors_perf.PNG    tb:risk_factors_perf — per factor: annualized
      return, volatility, Sharpe (rf = 0), maximum drawdown, skewness, and
      vs-Equity regression statistics (annualized alpha, beta, R^2, p-value
      of alpha), Dec 2004 - Jun 2026. The empirical-Sharpe column of
      tab:factor_construction is written out here and joined by run_snapshot_tables.
  risk_factors_corr.PNG    tb:risk_factors_corr — EWMA correlation matrix with
      annualized EWMA volatilities on the diagonal, on WEEKLY W-WED returns
      derived from the stored factor_covar.csv used by every solve, the
      covariance specification of the model. An earlier draft's caption cited
      monthly returns with span 36; both specifications print to the console,
      and only the model specification is written.
  risk_factors_annual.PNG  tb:risk_factors_annual — calendar-year excess
      returns 2005 to 2026 YTD as a heatmap table.
  exhibit_risk_factors_perf.tex, exhibit_risk_factors_corr.tex  the first two
      tables as typeset rows, the form the manuscript includes (written to
      replication/figures).

Units: returns, volatilities, alphas and drawdowns are decimal per annum and
print as percent; Sharpe, beta, R^2, skewness and p-values are dimensionless.
Main entry point: run_local_test(local_test).

Does not belong here: the factor premia (a config quantity, run_snapshot_tables)
and any asset-level statistic (run_universe_exhibits).
"""
# packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple
# qis / project
import qis as qis
from qis import TimePeriod, PerfParams, PerfStat
import exhibit_style as es
from governed_cma_projection import SNAPSHOT, load_paper_inputs
from run_snapshot_tables import build_factor_returns

HISTORY_START = '2004-12-31'      # last business day of 2004, so calendar 2005 is complete
HISTORY_END = load_paper_inputs().manifest['valuation_date']
BENCHMARK_FACTOR = 'Equity'       # the regression benchmark of tb:risk_factors_perf

# covariance specification of the model
CORR_FREQ = 'W-WED'
CORR_SPAN = 520                   # weeks, ~5 years
CORR_ANNUALISATION = 52.0
# the specification an earlier draft's caption cited, printed for comparison only
LEGACY_CORR_FREQ = 'ME'
LEGACY_CORR_SPAN = 36
LEGACY_ANNUALISATION = 12.0

PERF_COLUMNS: List[PerfStat] = [PerfStat.PA_RETURN, PerfStat.VOL, PerfStat.SHARPE_RF0,
                                PerfStat.MAX_DD, PerfStat.SKEWNESS, PerfStat.ALPHA_AN,
                                PerfStat.BETA, PerfStat.R2, PerfStat.ALPHA_PVALUE]

# empirical-SR values printed in an earlier draft, for the reported comparison
R2_EMPIRICAL_SR: Dict[str, float] = {
    # Custom-factor values computed from this script's 2005-2026-Q2 output on 2026-08-12.
    'Credit EM': 0.175499, 'Carry G10': 0.164557, 'Carry EM': 0.514247,
    'Inflation': 0.05, 'Commodities': -0.07, 'Private Equity': 0.55, 'Rates Vol': 0.46,
}
R2_CREDIT_EQUITY_CORR = 0.9       # the value an earlier draft quotes
EMPIRICAL_SR_FILE = 'factor_empirical_sr.csv'


def load_factor_navs(snapshot: str = SNAPSHOT,
                     time_period: Optional[TimePeriod] = None,
                     ) -> pd.DataFrame:
    """the daily excess-return factor NAVs on a business-day grid, sliced to the exhibit window."""
    inputs = load_paper_inputs(snapshot=snapshot)
    navs = inputs.require_panel('factor_navs').asfreq('B', method='ffill')
    period = TimePeriod(HISTORY_START, HISTORY_END) if time_period is None else time_period
    navs = period.locate(navs)
    if navs.empty:
        raise ValueError(f"no factor NAVs inside the exhibit window, got {period!r}")
    return navs


# --------------------------------------------------------------------------
# tb:risk_factors_perf
# --------------------------------------------------------------------------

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
                                 file_name: str = 'exhibit_risk_factors_perf.tex',
                                 ) -> Path:
    """the tb:risk_factors_perf rows: the printed frame of format_factor_performance as a tex fragment.

    Percent signs move to the column header of the manuscript table and negative entries
    print with a math-mode minus.
    """
    formatted = format_factor_performance(table=table)
    lines = [
        '% ===== tb:risk_factors_perf rows =====',
        f"% Source: replication/run_factor_history_exhibits.py on cma_data snapshot {snapshot_tag}.",
        '% Columns: factor, p.a. return (%), vol (%), Sharpe (rf=0), max drawdown (%), skewness,',
        '%   annualized alpha (%), beta and R2 (%) to the Equity factor, p-value of alpha.',
        '',
    ]
    for factor, row in formatted.iterrows():
        cells = [f"{factor:<14s}"] + [es.tex_number(value) for value in row]
        lines.append("\t\t\t\t" + ' & '.join(cells) + " \\\\")
    return es.write_fragment(lines=lines, file_name=file_name)


def write_empirical_sr(table: pd.DataFrame,
                       local_path: Optional[Path] = None,     # default: replication/figures
                       ) -> Path:
    """the empirical Sharpe column consumed by tab:factor_construction in run_snapshot_tables."""
    folder = es.FRAGMENTS_PATH if local_path is None else Path(local_path)
    folder.mkdir(parents=True, exist_ok=True)
    file_path = folder / EMPIRICAL_SR_FILE
    table[PerfStat.SHARPE_RF0.to_str()].rename('empirical_sr').to_csv(file_path)
    print(f"empirical SR column written: {file_path}")
    return file_path


# --------------------------------------------------------------------------
# tb:risk_factors_corr
# --------------------------------------------------------------------------

def build_correlation_matrix(navs: pd.DataFrame,
                             freq: str = CORR_FREQ,
                             span: int = CORR_SPAN,
                             annualisation: float = CORR_ANNUALISATION,
                             ) -> pd.DataFrame:
    """EWMA correlation matrix with annualized EWMA volatilities on the diagonal.

    Correlations and volatilities come from one EWMA covariance on returns at
    `freq`, so the matrix is internally consistent: off-diagonal entries are
    correlations, diagonal entries are annualized volatilities.
    """
    if span <= 1:
        raise ValueError(f"span must exceed one period, got {span!r}")
    returns = qis.to_returns(prices=navs, freq=freq, drop_first=True, is_log_returns=False)
    covar = qis.compute_ewm_covar(a=returns.to_numpy(), span=span)
    vols = np.sqrt(np.diag(covar))
    corr = covar / np.outer(vols, vols)
    np.fill_diagonal(corr, vols * np.sqrt(annualisation))
    labels = es.factor_labels(navs.columns)
    matrix = pd.DataFrame(corr, index=labels, columns=labels)
    matrix.attrs['freq'] = freq
    matrix.attrs['span'] = span
    return matrix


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
                                 file_name: str = 'exhibit_risk_factors_corr.tex',
                                 ) -> Path:
    """the tb:risk_factors_corr rows: lower-triangular correlations, percent volatilities on the diagonal."""
    if list(matrix.index) != list(matrix.columns):
        raise ValueError(f"correlation matrix labels differ by axis, got {list(matrix.index)!r} "
                         f"and {list(matrix.columns)!r}")
    lines = [
        '% ===== tb:risk_factors_corr rows =====',
        f"% Source: replication/run_factor_history_exhibits.py on cma_data snapshot {snapshot_tag}.",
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
    return es.write_fragment(lines=lines, file_name=file_name)


def plot_correlation_matrix(matrix: pd.DataFrame,
                            figsize: Tuple[float, float] = (9.2, 6.2),
                            fontsize: int = 9,
                            ) -> plt.Figure:
    """lower-triangular correlation heatmap with annualized vols on the diagonal.

    Keeps the frozen exhibit's grammar: PiYG diverging map centred at zero,
    upper triangle blank, rotated column headers, diagonal cells drawn neutral
    and outlined so the volatilities read as a different quantity from the
    correlations around them.
    """
    vols = pd.Series(np.diag(matrix.values), index=matrix.index)
    values = matrix.values.copy()
    np.fill_diagonal(values, 0.0)                 # neutral in the diverging map, text overlaid below
    lower = pd.DataFrame(values, index=matrix.index, columns=matrix.columns)
    lower = lower.mask(np.triu(np.ones(lower.shape, dtype=bool), k=1))
    annotations = np.array(
        [['' if j > i else (f"{1e2 * vols.iloc[i]:.1f}%" if i == j else f"{lower.iloc[i, j]:.2f}")
          for j in range(len(lower))] for i in range(len(lower))], dtype=object)

    fig, ax = plt.subplots(figsize=figsize)
    qis.plot_heatmap(df=lower, cmap='PiYG', var_format=None, annot=annotations,
                     fontsize=fontsize, vmin=-1.0, vmax=1.0, ax=ax)
    for i in range(len(lower)):                   # outline the volatility cells
        ax.add_patch(plt.Rectangle((i, i), 1.0, 1.0, fill=False,
                                   edgecolor=es.BLUE, lw=1.4, zorder=5))
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# tb:risk_factors_annual
# --------------------------------------------------------------------------

def build_annual_returns(navs: pd.DataFrame,
                         add_total_column: bool = True,
                         ) -> pd.DataFrame:
    """calendar-year excess returns per factor, plus the window total, factors down."""
    year_end = navs.resample('YE').last()
    annual = year_end.pct_change().dropna(how='all')
    annual.index = [str(date.year) for date in annual.index]
    annual.columns = es.factor_labels(annual.columns)
    table = annual.T                      # factors down, years across, as in the frozen exhibit
    if add_total_column:
        table['Total'] = navs.iloc[-1].values / navs.iloc[0].values - 1.0
    return table


def plot_annual_returns(annual: pd.DataFrame,
                        figsize: Tuple[float, float] = (16.0, 4.0),
                        fontsize: int = 8,
                        ) -> plt.Figure:
    """calendar-year heatmap in the frozen exhibit's grammar (RdYlGn, rotated year headers)."""
    fig, ax = plt.subplots(figsize=figsize)
    qis.plot_heatmap(df=annual, cmap='RdYlGn', var_format='{:.0%}', fontsize=fontsize,
                     date_format=None, vmin=-0.45, vmax=0.45, ax=ax)
    total_column = list(annual.columns).index('Total') if 'Total' in annual.columns else None
    if total_column is not None:          # separate the window total from the calendar years
        ax.axvline(total_column, color=es.BLUE, lw=1.4, zorder=5)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def run_factor_history_exhibits(snapshot: str = SNAPSHOT,
                                save_outputs: bool = True,
                                ) -> Dict[str, pd.DataFrame]:
    """build and write the three factor-history exhibits, with both correlation specifications printed."""
    # tb:risk_factors_corr renders the frozen risk-model covariance and needs no factor history,
    # so it is written first; the factor NAVs below are licensed and stop the rest without them
    production_corr = build_production_correlation_matrix(load_paper_inputs(snapshot=snapshot))
    if save_outputs:
        es.save_figure(plot_correlation_matrix(matrix=production_corr), 'risk_factors_corr.PNG')
        write_correlation_matrix_tex(matrix=production_corr,
                                     snapshot_tag=production_corr.attrs['snapshot'])
    navs = load_factor_navs(snapshot=snapshot)
    print('=' * 78)
    print(f"Factor-history exhibits, cut {snapshot}, "
          f"{navs.index[0].date()} to {navs.index[-1].date()}")
    print('=' * 78)

    performance = build_factor_performance(navs=navs)
    print('\n--- tb:risk_factors_perf ---')
    print(performance.round(4).to_string())
    empirical_sr = performance[PerfStat.SHARPE_RF0.to_str()]
    diff = pd.DataFrame({'r2_printed': pd.Series(R2_EMPIRICAL_SR),
                         'regenerated': empirical_sr.reindex(R2_EMPIRICAL_SR)})
    diff['delta'] = diff['regenerated'] - diff['r2_printed']
    print('\nempirical SR for tab:factor_construction, earlier draft vs regenerated:')
    print(diff.round(2).to_string())

    legacy_corr = build_correlation_matrix(navs=navs, freq=LEGACY_CORR_FREQ,
                                           span=LEGACY_CORR_SPAN,
                                           annualisation=LEGACY_ANNUALISATION)
    print(f"\n--- tb:risk_factors_corr, model spec "
          f"({CORR_FREQ}, span {CORR_SPAN}) — this is what is written ---")
    print(production_corr.round(2).to_string())
    print(f"\n--- tb:risk_factors_corr, LEGACY spec of an earlier draft's caption "
          f"({LEGACY_CORR_FREQ}, span {LEGACY_CORR_SPAN}) — console only ---")
    print(legacy_corr.round(2).to_string())
    print("\nmax |model - legacy| off-diagonal correlation: "
          f"{float((production_corr - legacy_corr).abs().where(~np.eye(len(production_corr), dtype=bool)).max().max()):.2f}")
    for factor in production_corr.index:
        if factor.startswith('Credit'):
            print(f"{factor}-Equity correlation: model spec "
                  f"{float(production_corr.loc[factor, 'Equity']):.2f} "
                  f"(legacy spec {float(legacy_corr.loc[factor, 'Equity']):.2f})")

    annual = build_annual_returns(navs=navs)
    print('\n--- tb:risk_factors_annual ---')
    print((1e2 * annual).round(1).to_string())
    # acceptance gate: the 2022 column must reproduce the annual stress column of tab:factor_returns
    scenario_table = build_factor_returns(inputs=load_paper_inputs(snapshot=snapshot))
    scenario_2022 = scenario_table['annual_stress_pct'].rename(index=es.factor_label)
    gap_2022 = float((1e2 * annual['2022'] - scenario_2022).abs().max())
    print(f"\nacceptance: 2022 column vs tab:factor_returns annual stress column, "
          f"max |delta| = {gap_2022:.2e} pp")
    if gap_2022 > 1e-8:
        raise ValueError(f"2022 annual returns disagree with tab:factor_returns, "
                         f"got max gap {gap_2022!r} pp")

    if save_outputs:
        performance_figure = es.table_figure(df=format_factor_performance(table=performance),
                                            column_width=1.05,
                                            first_column_width=1.65,
                                            special_columns_colors=[(0, '#c6e2f0')])
        es.save_figure(performance_figure, 'risk_factors_perf.PNG')
        write_factor_performance_tex(table=performance,
                                     snapshot_tag=production_corr.attrs['snapshot'])

        es.save_figure(plot_annual_returns(annual=annual), 'risk_factors_annual.PNG')

        write_empirical_sr(table=performance)
        write_factor_history_notes(production_corr=production_corr, legacy_corr=legacy_corr,
                                   navs=navs)
    return {'performance': performance, 'correlation': production_corr,
            'correlation_legacy': legacy_corr, 'annual': annual}


def write_factor_history_notes(production_corr: pd.DataFrame,
                               legacy_corr: pd.DataFrame,
                               navs: pd.DataFrame,
                               file_name: str = 'exhibit_factor_history_notes.tex',
                               ) -> Path:
    """State the data window and return conventions of the factor-history exhibits."""
    lines = [
        '% ===== Caption notes for the three restored factor-history exhibits =====',
        '% Source: replication/run_factor_history_exhibits.py on cma_data snapshot 2026_matf_cma_current_20260930.',
        f"% Window: {navs.index[0].date()} to {navs.index[-1].date()} (calendar 2005 onward).",
        '%',
        '% tb:risk_factors_perf — the NAVs are excess-return NAVs, so the Sharpe column',
        '%   carries rf = 0 by construction and the regression is against the Equity factor.',
        '%',
        '% tb:risk_factors_corr — derived directly from the frozen model covariance:',
        f"%   EWMA-demeaned weekly ({CORR_FREQ}) factor log returns, span {CORR_SPAN} weeks,",
        '%   annualization factor 52, with annualized volatilities on the diagonal.',
        '%   The legacy monthly/span-36 calculation is a separate diagnostic only.',
        '%',
        '% tb:risk_factors_annual — final column is 2026 year-to-date through 30 June 2026.',
    ]
    for factor in production_corr.index:
        if factor.startswith('Credit'):
            lines.append(f"% {factor}-Equity correlation: "
                         f"{float(production_corr.loc[factor, 'Equity']):.2f} model; "
                         f"{float(legacy_corr.loc[factor, 'Equity']):.2f} legacy.")
    return es.write_fragment(lines=lines, file_name=file_name)


class LocalTests(str, Enum):
    ALL_EXHIBITS = 'all_exhibits'
    CORRELATION_SPEC_DIFF = 'correlation_spec_diff'


def run_local_test(local_test: LocalTests) -> None:
    """Run local tests for development and debugging purposes."""
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 500)
    pd.set_option('display.width', 300)

    if local_test == LocalTests.ALL_EXHIBITS:
        run_factor_history_exhibits()

    elif local_test == LocalTests.CORRELATION_SPEC_DIFF:
        navs = load_factor_navs()
        print(build_correlation_matrix(navs=navs).round(3).to_string())
        print(build_correlation_matrix(navs=navs, freq=LEGACY_CORR_FREQ,
                                      span=LEGACY_CORR_SPAN,
                                      annualisation=LEGACY_ANNUALISATION).round(3).to_string())

    else:
        raise NotImplementedError(f"{local_test}")


if __name__ == '__main__':
    run_local_test(local_test=LocalTests.ALL_EXHIBITS)
