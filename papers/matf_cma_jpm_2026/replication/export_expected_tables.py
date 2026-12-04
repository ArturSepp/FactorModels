"""
Expected values of the configuration-tier exhibits, written from the public run and compared on rerun.

One CSV per exhibit in expected/, in long format (panel, row, column, value), MATF and Consensus only:
  ex01_provider_saa             optimal weights and statistics of the benchmark, MATF and Consensus books
  ex02_provider_decomposition   implied premia and squared Sharpe accounting of MATF and Consensus
  ex03_factor_premia            premia, components, volatility and ratio per factor
  ex04_construction_waterfall   the declared channels behind the construction chart
  ex05_admission_audit          per-sleeve admission audit and the Cap 3 row
  ex06_budgeted_policy          admissions, statistics and weights of the baseline and budgeted policies
  s1_residual_visibility        visibility, expected share and the MATF share of the residual score
  s2_interval_half_widths       residual score and interval half-widths of MATF and Consensus
  s3_factor_construction        baskets, volatility targets and long-run inputs, without the empirical Sharpe
  s4_loadings_and_cmas          loadings, total CMAs, R-squared, alpha, residual and total volatility per sleeve
  s9_factor_correlations        correlations and volatilities of the frozen factor covariance
  s10_currency_conversion       conversion terms of the non-USD equity sleeves and of the hedged share class
Every value comes from the builders the exhibit scripts call; nothing is computed here. Numbers keep
full precision. Exhibits 1 and 6 and the panels they share go through the optimiser and are compared
within OPTIMISER_TOLERANCE; every other number within DETERMINISTIC_TOLERANCE.
S1 and S2 read the folder written by audit_current_gls.py, given by --evidence.
S10 reads its own input file in data/public.
Entry point: run_local(local=...) under __main__.
"""
# packages
import argparse
import math
import numpy as np
import pandas as pd
from enum import Enum
from pathlib import Path
from typing import Dict, List
# project
from governed_cma_projection import SNAPSHOT, load_paper_inputs
from run_provider_exhibits import build_consensus_column, build_provider_decomposition
from run_snapshot_tables import (build_nine_factors, build_admission_audit_table, build_cap3_audit_row,
                                 build_factor_construction)
from run_universe_exhibits import build_channels, build_cma_snapshot
from run_compliant_policy import build_compliant_policy_example
from run_factor_history_exhibits import build_production_correlation_matrix
from run_supplement_audit_exhibits import load_residual_visibility, load_interval_half_widths
from run_currency_conversion_exhibit import build_panel, load_conversion_inputs

EXPECTED_DIR = Path(__file__).resolve().parent / 'expected'
DETERMINISTIC_TOLERANCE = 1e-12   # absolute, annual decimals or ratios
OPTIMISER_TOLERANCE = 1e-6        # absolute, for portfolio weights and statistics of CLARABEL solves
OPTIMISED = ('ex01_provider_saa', 'ex06_budgeted_policy')
PUBLIC_FORECASTS = ['MATF', 'Consensus']


class Locals(Enum):
    WRITE_EXPECTED = 1
    COMPARE_EXPECTED = 2


def long_format(panels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack named frames into panel, row, column, value; values keep their full precision."""
    records: List[dict] = []
    for panel, frame in panels.items():
        frame = frame.to_frame() if isinstance(frame, pd.Series) else frame
        for row, values in frame.iterrows():
            for column, value in values.items():
                records.append({'panel': panel, 'row': str(row), 'column': str(column), 'value': value})
    return pd.DataFrame.from_records(records, columns=['panel', 'row', 'column', 'value'])


def build_expected_tables(evidence_dir: Path) -> Dict[str, pd.DataFrame]:
    """The configuration-tier exhibits as long frames, keyed by file stem."""
    inputs = load_paper_inputs(snapshot=SNAPSHOT)
    consensus = build_consensus_column(inputs=inputs)
    decomposition = build_provider_decomposition(inputs=inputs, excess_vectors=consensus['excess_vectors'],
                                                 held_at_matf=list(consensus['held_at_matf']))
    compliant = build_compliant_policy_example(inputs)
    visibility = load_residual_visibility(evidence_dir=evidence_dir)
    construction = build_factor_construction(inputs=inputs, empirical_sr=None).drop(columns=['empirical_sr'])
    conversion = load_conversion_inputs()
    return {
        'ex01_provider_saa': long_format({'weights': consensus['weights'], 'statistics': consensus['stats']}),
        'ex02_provider_decomposition': long_format({'decomposition': decomposition.loc[PUBLIC_FORECASTS]}),
        'ex03_factor_premia': long_format({'factors': build_nine_factors(inputs=inputs)}),
        'ex04_construction_waterfall': long_format({'channels': build_channels(inputs=inputs)}),
        'ex05_admission_audit': long_format({'sleeves': build_admission_audit_table(inputs=inputs),
                                             'cap3': build_cap3_audit_row(inputs=inputs)}),
        'ex06_budgeted_policy': long_format({'admissions': compliant['admissions'],
                                             'statistics': compliant['statistics'],
                                             'weights': compliant['weights']}),
        's1_residual_visibility': long_format({'sleeves': visibility[[c for c in visibility.columns
                                                                      if c in ('sleeve', 'asset_class', 'visibility',
                                                                               'expected_share', 'share_MATF')]]}),
        's2_interval_half_widths': long_format({'forecasts': load_interval_half_widths(evidence_dir=evidence_dir)
                                               .loc[PUBLIC_FORECASTS]}),
        's3_factor_construction': long_format({'factors': construction}),
        's4_loadings_and_cmas': long_format({'sleeves': build_cma_snapshot(inputs=inputs)}),
        's9_factor_correlations': long_format({'matrix': build_production_correlation_matrix(inputs)}),
        's10_currency_conversion': long_format({'usd_book': build_panel(inputs=conversion, reference='USD'),
                                                'chf_book': build_panel(inputs=conversion, reference='CHF')}),
    }


def write_expected(tables: Dict[str, pd.DataFrame], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for stem, table in tables.items():
        table.to_csv(output_dir / f"{stem}.csv", index=False, lineterminator='\n')


def compare_expected(tables: Dict[str, pd.DataFrame], expected_dir: Path) -> pd.DataFrame:
    """Per exhibit: cells compared, the largest numeric gap, and whether every cell is within tolerance."""
    rows = {}
    for stem, table in tables.items():
        expected = pd.read_csv(expected_dir / f"{stem}.csv", keep_default_na=False, dtype=str)
        fresh = table.astype({'value': str}).reset_index(drop=True)
        if not expected[['panel', 'row', 'column']].equals(fresh[['panel', 'row', 'column']]):
            raise ValueError(f"{stem}: rows or columns differ from the expected table")
        tolerance = OPTIMISER_TOLERANCE if stem in OPTIMISED else DETERMINISTIC_TOLERANCE
        gaps, text_mismatches = [], 0
        for want, got in zip(expected['value'], table['value']):
            if want == '' and (got is None or (isinstance(got, float) and math.isnan(got))):
                continue  # an empty cell is written for a missing value
            try:
                want_number, got_number = float(want), float(got)
            except (TypeError, ValueError):
                text_mismatches += str(got) != want
                continue
            if math.isnan(want_number) and math.isnan(got_number):
                continue
            gaps.append(abs(want_number - got_number))
        largest = max(gaps) if gaps else 0.0
        rows[stem] = {'cells': len(expected), 'max_abs_gap': largest, 'tolerance': tolerance,
                      'text_mismatches': text_mismatches,
                      'pass': bool(largest <= tolerance and text_mismatches == 0 and np.isfinite(largest))}
    return pd.DataFrame(rows).T


def run_local(local: Locals,
              evidence_dir: Path,
              expected_dir: Path = EXPECTED_DIR
              ) -> None:
    tables = build_expected_tables(evidence_dir=evidence_dir)
    if local == Locals.WRITE_EXPECTED:
        write_expected(tables=tables, output_dir=expected_dir)
        print(f"expected tables written: {expected_dir}")
    elif local == Locals.COMPARE_EXPECTED:
        report = compare_expected(tables=tables, expected_dir=expected_dir)
        print(report.to_string())
        if not report['pass'].all():
            raise SystemExit('expected tables differ beyond tolerance')
        print('all expected tables match')
    else:
        raise ValueError(f"unknown local, got {local!r}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Write or compare the expected configuration-tier tables.')
    parser.add_argument('--evidence', type=Path, required=True, help='folder written by audit_current_gls.py --output')
    parser.add_argument('--expected', type=Path, default=EXPECTED_DIR)
    parser.add_argument('--write', action='store_true', help='write the expected tables instead of comparing')
    args = parser.parse_args()
    run_local(local=Locals.WRITE_EXPECTED if args.write else Locals.COMPARE_EXPECTED,
              evidence_dir=args.evidence, expected_dir=args.expected)
