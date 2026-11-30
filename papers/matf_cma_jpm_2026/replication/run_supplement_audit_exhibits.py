"""
Row fragments for the two audit exhibits of the online supplement, Section A.

Reads the stored GLS audit evidence written by audit_current_gls.py and typesets
  exhibit_residual_visibility.tex   residual visibility (P_perp)_ii = 1 - GLS leverage of each sleeve,
                                    its expected share (P_perp)_ii / nu of the residual score, and the
                                    observed shares of S2_h for selected forecasts
  exhibit_interval_half_widths.tex  half-widths (upper - lower) / 2 of the conditional 95% intervals of
                                    the implied premia of each forecast, with S2_h
Both use the common 17-sleeve audit universe at credited-alpha multiplier a = 0.
The forecasts are those the audit evidence holds. Without the licensed provider vectors the
audit holds MATF and Consensus only, and the rows and share columns of A to D are left out.
Units: the evidence holds annual decimals. Visibility and S2_h print as decimals, shares in
percent, half-widths in percentage points per annum.
Entry point: run_local(local=...) under __main__; --evidence selects the folder that
audit_current_gls.py wrote, and MATF_CMA_OUTPUT a caller-given output directory.
No estimation happens here. GLS, leverage and intervals come from factormodels through
audit_current_gls.py, and changes to those numbers belong there.
"""
# packages
import argparse
import json
import os
import pandas as pd
from enum import Enum
from pathlib import Path
from typing import Dict, List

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


class Locals(Enum):
    RESIDUAL_VISIBILITY = 1
    INTERVAL_HALF_WIDTHS = 2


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
              output_dir: Path = OUTPUT_DIR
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

    else:
        raise ValueError(f"unknown local, got {local!r}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Row fragments of the two audit exhibits of the online supplement.')
    parser.add_argument('--evidence', type=Path, default=EVIDENCE_DIR,
                        help='folder written by audit_current_gls.py --output')
    args = parser.parse_args()
    for local_ in Locals:
        run_local(local=local_, evidence_dir=args.evidence)
