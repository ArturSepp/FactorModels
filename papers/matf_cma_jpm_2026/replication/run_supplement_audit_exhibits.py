"""
Row fragments and one figure for the audit exhibits of the online supplement, Section A.

Reads the stored GLS audit evidence written by audit_current_gls.py and writes
  exhibit_residual_visibility.tex   residual visibility (P_perp)_ii = 1 - GLS leverage of each sleeve,
                                    its expected share (P_perp)_ii / nu of the residual score, and the
                                    observed shares of S2_h for selected forecasts
  exhibit_interval_half_widths.tex  half-widths (upper - lower) / 2 of the conditional 95% intervals of
                                    the implied premia of each forecast, with S2_h
  implied_premia_intervals.pdf      implied premium lambda_gls,j with its conditional 95% interval
                                    [lower_j, upper_j] per forecast against the calibrated premium
                                    lambda_j, for the six premia of the article's provider-decomposition
                                    exhibit; the interval excludes lambda_j when lower_j > lambda_j or
                                    upper_j < lambda_j
  implied_premia_interval_claims.json  the numbers that Section A quotes from that figure
All use the common 17-sleeve audit universe at credited-alpha multiplier a = 0. The claims file also
holds the MATF Commodities premium at a = 0, 0.5 and 1.
The forecasts are those the audit evidence holds. Without the licensed provider vectors the
audit holds MATF and Consensus only, and the rows and share columns of A to D are left out.
Units: the evidence holds annual decimals. Visibility and S2_h print as decimals, shares in
percent, half-widths in percentage points per annum, the figure and the claims file in percent
per annum.
Entry point: run_local(local=...) under __main__; --evidence selects the folder that
audit_current_gls.py wrote, and MATF_CMA_OUTPUT a caller-given output directory.
No estimation happens here. GLS, leverage and intervals come from factormodels through
audit_current_gls.py, and changes to those numbers belong there.
"""
# packages
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from enum import Enum
from matplotlib.lines import Line2D
from pathlib import Path
from typing import Dict, List, Optional
# qis / project
import exhibit_style as es

EVIDENCE_DIR = Path(__file__).resolve().parent / 'evidence' / 'q3_model_pe060_20261029' / 'gls_current'
OUTPUT_DIR = (Path(os.environ['MATF_CMA_OUTPUT']) if os.environ.get('MATF_CMA_OUTPUT')
              else Path(__file__).resolve().parent / 'figures')
UNIVERSE = 'common17'  # the 17 sleeves with a survey line
ALPHA_WEIGHT = 0.0  # credited-alpha multiplier a of the audit
# row order and labels of the article's provider-decomposition exhibit
FORECAST_LABELS: Dict[str, str] = {'MATF': 'MATF', 'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D',
                                   'Consensus': 'Consensus (43 advisors)'}
SHARE_FORECASTS: List[str] = ['B', 'MATF']  # observed shares of S2_h printed beside the visibility
FACTOR_ORDER: List[str] = ['Equity', 'Rates', 'Credit IG', 'Credit HY', 'Credit EM', 'Carry FX', 'Inflation',
                           'Commodities', 'Private Equity', 'Rates Vol', 'Fx']
TOLERANCE = 1e-8
# the six premia of the article's provider-decomposition exhibit, in its column order
PANEL_FACTORS: List[str] = ['Equity', 'Rates', 'Credit IG', 'Credit HY', 'Credit EM', 'Private Equity']
CLAIM_FORECAST = 'MATF'  # forecast whose premium Section A quotes across credited-alpha multipliers
CLAIM_FACTOR = 'Commodities'
CLAIM_ALPHA_WEIGHTS: List[float] = [0.0, 0.5, 1.0]
HALF_WIDTH_TARGET = 0.01  # reporting target of Section A: one percentage point per annum, as a decimal


class Locals(Enum):
    RESIDUAL_VISIBILITY = 1
    INTERVAL_HALF_WIDTHS = 2
    IMPLIED_PREMIA_INTERVALS = 3


def view_dir(evidence_dir: Path,
             forecast: str
             ) -> Path:
    """Folder of one audit view, for example common17_B_credited_alpha_0."""
    folder = evidence_dir / f"{UNIVERSE}_{forecast}_credited_alpha_{ALPHA_WEIGHT:g}"
    if not folder.is_dir():
        raise ValueError(f"audit view not found, got {folder}")
    return folder


def available_forecasts(evidence_dir: Path,
                        forecasts: List[str]
                        ) -> List[str]:
    """The forecasts of the list whose audit view the evidence holds; MATF and Consensus are required."""
    present = [f for f in forecasts
               if (evidence_dir / f"{UNIVERSE}_{f}_credited_alpha_{ALPHA_WEIGHT:g}").is_dir()]
    missing = [f for f in ('MATF', 'Consensus') if f in forecasts and f not in present]
    if missing:
        raise ValueError(f"audit views of {missing!r} not found in {evidence_dir}")
    return present


def load_residual_visibility(evidence_dir: Path = EVIDENCE_DIR) -> pd.DataFrame:
    """Per sleeve: name, asset class, visibility, expected share, and observed shares of S2_h."""
    leverages: Dict[str, pd.Series] = {}
    share_forecasts = available_forecasts(evidence_dir=evidence_dir, forecasts=SHARE_FORECASTS)
    for forecast in available_forecasts(evidence_dir=evidence_dir, forecasts=list(FORECAST_LABELS)):
        refits = pd.read_csv(view_dir(evidence_dir=evidence_dir, forecast=forecast) / 'diagnostic_factor_leave_one_out.csv')
        by_asset = refits.groupby('excluded_asset', sort=False)['gls_leverage']
        if (by_asset.max() - by_asset.min()).abs().max() > TOLERANCE:
            raise ValueError(f"leverage differs across factors for forecast {forecast!r}")
        leverages[forecast] = by_asset.first()
    leverage = pd.DataFrame(leverages)
    if leverage.sub(leverage.iloc[:, 0], axis=0).abs().max().max() > TOLERANCE:
        raise ValueError('leverage must be the same for every forecast on a common loading matrix')
    reference = view_dir(evidence_dir=evidence_dir, forecast=share_forecasts[0])
    assets = pd.read_csv(reference / 'diagnostic_assets.csv', index_col=0)
    nu = json.loads((reference / 'diagnostic_summary.json').read_text())['residual_dimension']
    table = assets[['sleeve', 'asset_class']].copy()
    table['visibility'] = 1.0 - leverage.iloc[:, 0].reindex(table.index)
    if table['visibility'].isna().any() or abs(table['visibility'].sum() - nu) > TOLERANCE:
        raise ValueError(f"visibilities must sum to the residual dimension {nu}, got {table['visibility'].sum()!r}")
    table['expected_share'] = table['visibility'] / nu
    for forecast in share_forecasts:
        shares = pd.read_csv(view_dir(evidence_dir=evidence_dir, forecast=forecast) / 'diagnostic_assets.csv',
                             index_col=0)['residual_share'].reindex(table.index)
        if abs(shares.sum() - 1.0) > TOLERANCE:
            raise ValueError(f"residual shares of forecast {forecast!r} must sum to one, got {shares.sum()!r}")
        table[f"share_{forecast}"] = shares
    return table


def load_interval_half_widths(evidence_dir: Path = EVIDENCE_DIR) -> pd.DataFrame:
    """Per forecast: S2_h and the half-widths of the conditional intervals, one column per factor."""
    intervals = pd.read_csv(evidence_dir / 'conditional_intervals_all_views.csv')
    intervals = intervals[(intervals['universe'] == UNIVERSE) & (intervals['alpha_weight'] == ALPHA_WEIGHT)]
    if set(intervals['status']) != {'conditional_working_model'}:
        raise ValueError(f"unexpected interval status, got {sorted(set(intervals['status']))}")
    intervals = intervals.assign(half_width=(intervals['upper'] - intervals['lower']) / 2.0)
    table = intervals.pivot(index='provider', columns='factor', values='half_width')
    forecasts = available_forecasts(evidence_dir=evidence_dir, forecasts=list(FORECAST_LABELS))
    missing = [name for name in FACTOR_ORDER if name not in table.columns] + [f for f in forecasts if f not in table.index]
    if missing or table.shape != (len(forecasts), len(FACTOR_ORDER)):
        raise ValueError(f"interval table does not match the audit universe, missing {missing}, shape {table.shape}")
    table = table.loc[forecasts, FACTOR_ORDER]
    scores = {forecast: json.loads((view_dir(evidence_dir=evidence_dir, forecast=forecast)
                                    / 'diagnostic_summary.json').read_text())['residual_sharpe2']
              for forecast in forecasts}
    table.insert(0, 'residual_sharpe2', pd.Series(scores))
    return table


def load_implied_premia_intervals(evidence_dir: Path = EVIDENCE_DIR,
                                  factors: Optional[List[str]] = None,  # default: PANEL_FACTORS
                                  alpha_weight: float = ALPHA_WEIGHT  # credited-alpha multiplier a
                                  ) -> pd.DataFrame:
    """Per factor and forecast: implied premium, interval bounds, calibrated premium, exclusion flag.

    Annual decimals. excludes is True when the interval does not contain the calibrated premium.
    """
    factors = PANEL_FACTORS if factors is None else factors
    intervals = pd.read_csv(evidence_dir / 'conditional_intervals_all_views.csv')
    intervals = intervals[(intervals['universe'] == UNIVERSE) & (intervals['alpha_weight'] == alpha_weight)]
    if intervals.empty or set(intervals['status']) != {'conditional_working_model'}:
        raise ValueError(f"unexpected interval rows at alpha_weight {alpha_weight!r}, "
                         f"got status {sorted(set(intervals['status']))}")
    calibrated = pd.read_csv(evidence_dir / 'calibrated_factor_premia.csv', index_col=0)['base']
    missing = [factor for factor in factors if factor not in calibrated.index]
    if missing:
        raise ValueError(f"calibrated premia not found, got {missing!r}")
    forecasts = available_forecasts(evidence_dir=evidence_dir, forecasts=list(FORECAST_LABELS))
    wanted = [(factor, forecast) for factor in factors for forecast in forecasts]
    table = intervals.rename(columns={'provider': 'forecast'}).set_index(['factor', 'forecast'])
    absent = [pair for pair in wanted if pair not in table.index]
    if absent or table.index.duplicated().any():
        raise ValueError(f"interval rows do not match the audit views, missing {absent}")
    table = table.loc[wanted, ['estimate', 'lower', 'upper']].reset_index()
    if ((table['lower'] > table['estimate']) | (table['estimate'] > table['upper'])).any():
        raise ValueError('interval bounds must bracket the implied premium')
    table = table.assign(calibrated=table['factor'].map(calibrated))
    table = table.assign(excludes=(table['lower'] > table['calibrated']) | (table['upper'] < table['calibrated']))
    return table


def plot_implied_premia_intervals(table: pd.DataFrame) -> plt.Figure:
    """One panel per factor: implied premium and conditional interval per forecast, percent per annum.

    The dashed line marks the calibrated premium. A filled marker denotes an interval that excludes it.
    """
    factors = list(table['factor'].unique())
    forecasts = list(table['forecast'].unique())
    if len(factors) != 6:
        raise ValueError(f"the figure has six panels, got {len(factors)} factors")
    positions = np.arange(len(forecasts))[::-1]  # first forecast on top
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(7.2, 4.7), sharex=True, sharey=True)  # near print width
    for ax, factor in zip(axes.flat, factors):
        rows = table[table['factor'] == factor].set_index('forecast').loc[forecasts]
        estimate = 1e2 * rows['estimate'].to_numpy()
        lower = 1e2 * rows['lower'].to_numpy()
        upper = 1e2 * rows['upper'].to_numpy()
        calibrated = 1e2 * rows['calibrated'].iloc[0]
        ax.axvline(calibrated, color='black', lw=1.0, ls='--', zorder=2)
        for excludes, color, face in ((True, es.BLUE, es.BLUE), (False, es.GRAY, 'white')):
            mask = (rows['excludes'] == excludes).to_numpy()
            if mask.any():
                ax.errorbar(estimate[mask], positions[mask],
                            xerr=[(estimate - lower)[mask], (upper - estimate)[mask]],
                            fmt='o', color=color, markerfacecolor=face, markeredgecolor=color,
                            elinewidth=1.6, capsize=2.5, markersize=5.5, zorder=3)
        ax.set_title(es.factor_label(factor), loc='left', fontsize=9)
        ax.set_title(f"calibrated {calibrated:.2f}%", loc='right', fontsize=7.5, color=es.GRAY)
        ax.set_ylim(-0.6, len(forecasts) - 0.4)
        es.style_axis(ax=ax, grid_axis='x', fontsize=8)
    axes[0, 0].set_yticks(positions)
    axes[0, 0].set_yticklabels(forecasts)
    for ax in axes[1, :]:
        ax.set_xlabel('Implied premium, % per annum', fontsize=8)
    handles = [Line2D([], [], marker='o', color=es.BLUE, markerfacecolor=es.BLUE, lw=1.6, markersize=5.5,
                      label='Interval excludes the calibrated premium'),
               Line2D([], [], marker='o', color=es.GRAY, markerfacecolor='white', lw=1.6, markersize=5.5,
                      label='Interval includes the calibrated premium'),
               Line2D([], [], color='black', lw=1.0, ls='--', label='Calibrated premium')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    return fig


def build_interval_claims(evidence_dir: Path = EVIDENCE_DIR) -> Dict[str, object]:
    """The numbers that Section A quotes from the figure, in percent per annum."""
    columns = ['estimate', 'lower', 'upper', 'calibrated']
    percent = load_implied_premia_intervals(evidence_dir=evidence_dir)
    percent[columns] = 1e2 * percent[columns]
    excluded = percent[percent['excludes']]
    claims: Dict[str, object] = {
        'universe': UNIVERSE,
        'alpha_weight': ALPHA_WEIGHT,
        'unit': 'percent per annum',
        'intervals': int(len(percent)),
        'intervals_excluding_calibrated': int(len(excluded)),
        'excluded_pairs': [f"{row['factor']}: {row['forecast']}" for _, row in excluded.iterrows()],
        'rows': json.loads(percent.to_json(orient='records')),
    }
    by_alpha_weight: Dict[str, Dict[str, float]] = {}
    for alpha_weight in CLAIM_ALPHA_WEIGHTS:
        rows = load_implied_premia_intervals(evidence_dir=evidence_dir, factors=[CLAIM_FACTOR],
                                             alpha_weight=alpha_weight)
        row = rows[rows['forecast'] == CLAIM_FORECAST].iloc[0]
        by_alpha_weight[f"{alpha_weight:g}"] = {column: float(1e2 * row[column]) for column in columns}
    claims[f"{CLAIM_FORECAST}_{CLAIM_FACTOR}_by_alpha_weight"] = by_alpha_weight
    half_widths = load_interval_half_widths(evidence_dir=evidence_dir)
    claims['premia_with_half_width_below_one_pp'] = {
        forecast: [factor for factor in FACTOR_ORDER if half_widths.loc[forecast, factor] < HALF_WIDTH_TARGET]
        for forecast in half_widths.index}
    return claims


def write_rows(rows: List[str],
               header: List[str],
               file_name: str,
               output_dir: Path
               ) -> Path:
    """Write one row fragment with its provenance header, CRLF line ends as the other fragments."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / file_name
    path.write_bytes('\r\n'.join(header + rows + ['']).encode('utf-8'))
    return path


def run_local(local: Locals,
              evidence_dir: Path = EVIDENCE_DIR,
              output_dir: Path = OUTPUT_DIR,  # fragments and claims
              figures_dir: Path = es.FIGURES_PATH  # figures the manuscript calls
              ) -> None:
    source = f"% Source: replication/run_supplement_audit_exhibits.py on {evidence_dir.parent.name}/{evidence_dir.name} ({UNIVERSE}, a = {ALPHA_WEIGHT:g})."

    if local == Locals.RESIDUAL_VISIBILITY:
        table = load_residual_visibility(evidence_dir=evidence_dir)
        share_forecasts = available_forecasts(evidence_dir=evidence_dir, forecasts=SHARE_FORECASTS)
        rows: List[str] = []
        previous_class = None
        for _, row in table.iterrows():
            if previous_class is not None and row['asset_class'] != previous_class:
                rows.append('\t\t\t\\midrule')
            previous_class = row['asset_class']
            shares = ' & '.join(f"{100.0 * row[f'share_{forecast}']:.1f}" for forecast in share_forecasts)
            rows.append(f"\t\t\t{row['sleeve']} & {row['visibility']:.2f} & {100.0 * row['expected_share']:.1f} & {shares} \\\\")
        header = ['% ===== tab:residual_visibility rows =====', source,
                  f"% Columns: sleeve, visibility (P_perp)_ii, expected share (%), share of S2_h (%) for {', '.join(share_forecasts)}."]
        write_rows(rows=rows, header=header, file_name='exhibit_residual_visibility.tex', output_dir=output_dir)

    elif local == Locals.INTERVAL_HALF_WIDTHS:
        table = load_interval_half_widths(evidence_dir=evidence_dir)
        rows = []
        for forecast, label in FORECAST_LABELS.items():
            if forecast not in table.index:
                continue  # licensed provider vector, absent from this audit
            half_widths = ' & '.join(f"{100.0 * table.loc[forecast, factor]:.2f}" for factor in FACTOR_ORDER)
            rows.append(f"\t\t\t{label} & {table.loc[forecast, 'residual_sharpe2']:.2f} & {half_widths} \\\\")
        header = ['% ===== tab:interval_half_widths rows =====', source,
                  f"% Columns: forecast, S2_h, half-width (pp) for {', '.join(FACTOR_ORDER)}."]
        write_rows(rows=rows, header=header, file_name='exhibit_interval_half_widths.tex', output_dir=output_dir)

    elif local == Locals.IMPLIED_PREMIA_INTERVALS:
        table = load_implied_premia_intervals(evidence_dir=evidence_dir)
        es.save_figure(fig=plot_implied_premia_intervals(table=table),
                       file_name='implied_premia_intervals.pdf', local_path=figures_dir)
        claims = build_interval_claims(evidence_dir=evidence_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'implied_premia_interval_claims.json').write_text(json.dumps(claims, indent=2) + '\n',
                                                                         encoding='utf-8')

    else:
        raise ValueError(f"unknown local, got {local!r}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Row fragments and the interval figure of the audit exhibits of the online supplement.')
    parser.add_argument('--evidence', type=Path, default=EVIDENCE_DIR,
                        help='folder written by audit_current_gls.py --output')
    args = parser.parse_args()
    for local_ in Locals:
        run_local(local=local_, evidence_dir=args.evidence)
