"""Return construction waterfall and the sleeve loading matrix."""
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from . import style as es
from .inputs import mean_adjustment, scenario_change

# Blanking threshold for the printed beta cells. The table prints two
# decimals, so anything below half a printed unit rounds to 0.00 and would render as
# a spurious "0.00" or "-0.00" against a caption that promises blank = zero exposure.
# Blanking at 0.005 makes the rendered table match the caption exactly and removes
# every signed zero. Sign-constraint zeros are exact zeros and fall inside it.
BETA_BLANK_TOL = 5e-3
IDENTITY_TOL = 1e-10             # decimal p.a.
ADDON_COLOR = es.LIGHT_BLUE       # regional premium blend, as in the frozen waterfall
ADMITTED_COLOR = es.ORANGE        # admitted historical alpha, as in the frozen waterfall

# Compact column headers for tb:cma_snapshot: factor betas plus three scenario CMAs in
# one printable width. Spelled out in the exhibit caption.
SNAPSHOT_HEADERS: Dict[str, str] = {
    'Equity': 'Eq', 'Rates': 'Rt', 'Credit': 'Cr', 'Credit EM': 'CrEM',
    'Credit IG US': 'CrIG', 'Credit HY US': 'CrHY',
    'Credit IG': 'CrIG', 'Credit HY': 'CrHY',
    'Carry G10': 'CyG10', 'Carry EM': 'CyEM', 'Carry FX': 'CyFX', 'Inflation': 'Inf',
    'Commodities': 'Cmd', 'Private Equity': 'PE', 'Rates Vol': 'RVol', 'Fx': 'FX',
}
CLASS_ABBREVIATIONS: Dict[str, str] = {'Bonds': 'Bonds', 'Equities': 'Equities',
                                       'Alternatives': 'Alts'}


def build_channels(inputs) -> pd.DataFrame:
    """the four declared channels per asset, asserted to sum to the published excess CMA.

    Columns: factor_implied (beta @ lambda), blend (equity_regional_addon),
    admitted (w_paper * alpha), gross_addon (zero on this universe), and
    published_excess. The assert is the reconciliation gate of these exhibits.
    """
    assets = inputs.assets
    factor_implied = pd.Series(inputs.betas.values @ inputs.factor_premia.values,
                               index=assets.index, name='factor_implied')
    blend = mean_adjustment(inputs).rename('blend')
    admitted = (assets['w_paper'] * assets['alpha'] + 0.0).rename('admitted')
    gross_addon = pd.Series(0.0, index=assets.index, name='gross_addon')
    published = (assets['factor_excess_cma'] + admitted).rename('published_excess')

    channels = pd.concat([factor_implied, blend, admitted, gross_addon, published], axis=1)
    stacked = channels[['factor_implied', 'blend', 'admitted', 'gross_addon']].sum(axis=1)
    gap = float((stacked - published).abs().max())
    if gap > IDENTITY_TOL:
        raise ValueError(f"declared channels do not sum to the published excess CMA, "
                         f"got max gap {gap!r} (add-on double-count?)")
    channels.attrs['reconciliation_gap_bp'] = 1e4 * gap
    return channels


def build_cma_snapshot(inputs, channels) -> pd.DataFrame:
    """per-asset betas, total CMAs under the three scenarios, R^2, alpha, residual and total vol.

    R^2 is the fit of the loading regression. Resid vol is sigma_eps (the square root of the
    diagonal of D) and Vol is the risk-model volatility sqrt(beta' Sigma_F beta + sigma_eps^2),
    so 1 - (Resid vol / Vol)^2 need not equal the regression R^2.
    """
    assets = inputs.assets
    rf_rate = float(assets['rf_rate'].iloc[0])
    base_excess = channels['published_excess']

    table = pd.DataFrame({'Ticker': [t.replace(' Index', '') for t in assets.index],
                          'Class': [CLASS_ABBREVIATIONS[c] for c in assets['asset_class']]},
                         index=assets.index)
    for factor in inputs.betas.columns:
        loading = inputs.betas[factor]
        # + 0.0 normalises the signed zero of exactly-negative-zero loadings
        table[SNAPSHOT_HEADERS[factor]] = [('' if abs(v) < BETA_BLANK_TOL else f"{v + 0.0:.2f}")
                                           for v in loading]
    for label, scenario in (('Base', None), ('Stress', 'stress'), ('Upside', 'upside')):
        excess = base_excess if scenario is None else \
            base_excess + scenario_change(inputs, scenario).to_numpy()
        table[label] = [f"{1e2 * (v + rf_rate):.1f}%" for v in excess]
    table['R2'] = [f"{1e2 * v:.0f}%" for v in assets['r2']]
    table['Alpha'] = [f"{1e2 * v:.1f}%" for v in assets['alpha']]
    table['Resid vol'] = [f"{1e2 * v:.1f}%" for v in assets['resid_vol']]
    table['Vol'] = [f"{1e2 * v:.1f}%" for v in assets['total_vol']]
    table.index = assets['sleeve']
    table.index.name = None
    table.attrs['rf_rate'] = rf_rate
    return table


def write_cma_snapshot_tex(table: pd.DataFrame,
                           snapshot_tag: str,
                           output_dir: Path,
                           file_name: str = 'exhibit_cma_snapshot.tex',
                           ) -> Path:
    """tb:cma_snapshot as two typeset panels: the printed frame of build_cma_snapshot as a tex fragment.

    Panel A holds the risk loadings and Panel B the total CMAs, the regression fit and the two
    volatilities, with the tickers. Percent signs move to the column headers, negative entries
    print with a math-mode minus, and a rule separates the asset-class blocks. Each panel sets
    its own column separation, so that the eleven loading columns fit the text width.
    """
    panel_b = ['Base', 'Stress', 'Upside', 'R2', 'Alpha', 'Resid vol', 'Vol']
    text_columns = ['Ticker', 'Class']
    missing = [column for column in text_columns + panel_b if column not in table.columns]
    if missing:
        raise ValueError(f"snapshot table lacks the columns {missing!r}, got {list(table.columns)!r}")
    panel_a = [column for column in table.columns if column not in text_columns + panel_b]

    def panel_rows(columns: List[str], with_ticker: bool = False) -> List[str]:
        rows, previous_class = [], None
        for sleeve, row in table.iterrows():
            if previous_class is not None and row['Class'] != previous_class:
                rows.append("\t\t\t\\midrule")
            previous_class = row['Class']
            cells = [es.tex_escape(sleeve)] + ([row['Ticker']] if with_ticker else []) \
                + [es.tex_number(row[column]) for column in columns]
            rows.append("\t\t\t" + ' & '.join(cells) + " \\\\")
        return rows

    lines = [
        '% ===== tb:cma_snapshot, two panels =====',
        f"% Source: replication/run_replication.py on cma_data snapshot {snapshot_tag}.",
        f"% Panel A: sleeve, risk loadings (blank if |beta| < {BETA_BLANK_TOL:g}).",
        '% Panel B: sleeve, ticker, base / stress / upside total CMA (%), R2 of the loading regression (%),',
        '%   historical alpha (%), residual vol (%), risk-model vol (%).',
        '',
        r"		\renewcommand{\arraystretch}{0.95}",   # two 18-row panels and the notes on one page
        r"		\setlength{\tabcolsep}{3pt}",
        r"		\textbf{Panel A: risk loadings}\\[2pt]",
        "\t\t\\begin{tabular}{@{}l " + 'r' * len(panel_a) + "@{}}",
        r"			\toprule",
        "\t\t\t\\textbf{Sleeve} & " + ' & '.join(rf"\textbf{{{column}}}" for column in panel_a) + r" \\",
        r"			\midrule",
        *panel_rows(columns=panel_a),
        r"			\bottomrule",
        r"		\end{tabular}",
        '',
        r"		\vspace*{0.5\baselineskip}",
        r"		\textbf{Panel B: total CMAs, regression fit and volatility}\\[2pt]",
        r"		\setlength{\tabcolsep}{5pt}",
        r"		\begin{tabular}{@{}ll rrr rrrr@{}}",
        r"			\toprule",
        r"			& & \multicolumn{3}{c}{\textbf{Total CMA (\%)}} & $\boldsymbol{R^2}$ & \textbf{Alpha} "
        r"& \textbf{Resid.\ vol} & \textbf{Vol} \\",
        r"			\cmidrule{3-5}",
        r"			\textbf{Sleeve} & \textbf{Ticker} & \textbf{Base} & \textbf{Stress} & \textbf{Upside} "
        r"& (\%) & (\%) & (\%) & (\%) \\",
        r"			\midrule",
        *panel_rows(columns=panel_b, with_ticker=True),
        r"			\bottomrule",
        r"		\end{tabular}",
    ]
    return es.write_fragment(lines=lines, file_name=file_name, local_path=output_dir)


def plot_construction_waterfall(channels: pd.DataFrame,
                                inputs,
                                figsize: Tuple[float, float] = (7.6, 4.7),
                                ) -> plt.Figure:
    """the main-text grammar: channels cumulated left to right, black tick at the total.

    A negative channel is hatched back from the running total, so the bar of a sleeve stays
    right of zero and the tick sits where the last segment ends. The value label goes to the
    right of the longest bar. The figure is sized for print at 0.9 of the text width, and the
    exhibit notes carry what an earlier version printed as a footer.
    """
    sleeves = list(es.sleeve_labels(inputs.assets))
    positions = np.arange(len(sleeves))[::-1]
    segments = [('factor_implied', r'Factor-implied  $\hat{\beta}_i^{\top}\lambda$', es.BLUE),
                ('blend', 'Pricing adjustment', ADDON_COLOR),
                ('admitted', r'Admitted historical alpha  $w_i \alpha_i$', ADMITTED_COLOR)]

    fig, ax = plt.subplots(figsize=figsize)
    running = np.zeros(len(sleeves))        # cumulative total after each channel
    reach = np.zeros(len(sleeves))          # right end of the drawn bar
    floor = np.zeros(len(sleeves))          # left end of the drawn bar
    handles = []
    for column, label, color in segments:
        values = 1e2 * channels[column].values
        positive = np.where(values >= 0.0, values, 0.0)
        negative = np.where(values < 0.0, values, 0.0)
        handles.append(ax.barh(positions, positive, left=running, color=color, height=0.66,
                               label=label, zorder=3, linewidth=0.0))
        if np.any(negative < 0.0):
            ax.barh(positions, negative, left=running, color=color, height=0.66, zorder=4,
                    hatch='////', edgecolor='white', linewidth=0.0)
            handles.append(Patch(facecolor=color, hatch='////', edgecolor='white', linewidth=0.0,
                                 label=f"{label} (negative)"))
        running = running + values
        reach = np.maximum(reach, running)
        floor = np.minimum(floor, running)

    totals = 1e2 * channels['published_excess'].values
    for position, total, right in zip(positions, totals, reach):
        ax.plot([total, total], [position - 0.34, position + 0.34], color='0.1', lw=2.0, zorder=5)
        ax.annotate(f"{total:.2f}", xy=(max(total, right) + 0.10, position), va='center', ha='left',
                    fontsize=8.8, color='0.15', zorder=5)

    ax.set_yticks(positions)
    ax.set_yticklabels(sleeves, fontsize=9.5)
    ax.set_xlim(min(0.0, 1.15 * float(np.min(floor))), 1.16 * float(max(totals.max(), reach.max())))
    ax.set_xlabel('Base excess CMA decomposition (% p.a.)', fontsize=10.0)
    ax.axvline(0.0, color='0.3', lw=0.8, zorder=2)
    for boundary in es.class_boundaries(inputs.assets):
        ax.axhline(len(sleeves) - boundary - 0.5, color='0.75', lw=0.9, ls='--', zorder=1)
    es.style_axis(ax=ax, grid_axis='x', fontsize=9.5)
    ax.legend(handles=handles, fontsize=9.0, loc='upper right', frameon=False)
    fig.tight_layout()
    return fig


def build(inputs, selected, folder):
    """Use the same channel identity for the chart and sleeve table."""
    panels = {}
    channels = build_channels(inputs)
    if "4" in selected:
        es.save_figure(plot_construction_waterfall(channels, inputs), "construction_waterfall.PNG", folder)
        panels["4"] = {"channels": channels}
    if "S4" in selected:
        table = build_cma_snapshot(inputs, channels)
        write_cma_snapshot_tex(table, inputs.tag, folder)
        panels["S4"] = {"sleeves": table}
    return panels
