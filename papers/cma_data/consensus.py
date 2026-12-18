"""
Horizon Actuarial survey forecasts on the shared sleeve universe.

The 2026 paper mapping reads the verified public survey lines from the supplied snapshot.
The original 2025 helper retains its own vintage and private reference table.

Builds the Consensus column of the providers table from the survey averages in
reference/horizon_actuarial_2025_average_assumptions.csv. Returns are the
survey's printed 10-year ARITHMETIC nominal total returns for a USD investor
(the providers-table basis), so no geometric-to-arithmetic lift is applied.
Every sleeve carries a source flag: PUBLISHED where the survey line matches the
sleeve in kind, CONVERTED where a proxy mapping applies judgment, and
HELD_AT_MATF where the survey has no line (the sleeve is held at the MATF value
and carries no cross-provider tilt, per the paper's provider-table convention).
Main entry points: build_consensus_provider() and get_horizon_survey().

Does not belong here: the anonymised provider vectors A-D (licensed inputs,
built by a private extractor that is not distributed) and any MATF quantity
(snapshots via loaders.py).
"""
# packages
import numpy as np
import pandas as pd
from enum import Enum
from pathlib import Path
from typing import Dict, Tuple, Optional

from .universe import PAPER_UNIVERSE
from .loaders import verify_manifest

REFERENCE_PATH = Path(__file__).parent / 'reference'
SURVEY_FILE = 'horizon_actuarial_2025_average_assumptions.csv'
DISTRIBUTIONS_FILE = 'horizon_actuarial_2025_distributions_10y.csv'
CONSENSUS_LABEL = 'Consensus'
SURVEY_VINTAGE = '2025-01'   # assumption sets effective around January 2025 (survey published 2025-08)


class ProviderSource(str, Enum):
    PUBLISHED = 'published'          # provider line matches the sleeve in kind
    CONVERTED = 'converted'          # proxied from a published line, mapping judgment applied
    HELD_AT_MATF = 'held_at_matf'    # no provider line; held at MATF, no cross-provider tilt


# sleeve ticker -> (survey category or None, source flag, mapping note)
HORIZON_MAP: Dict[str, Tuple[Optional[str], ProviderSource, str]] = {
    'LGTRTRUH Index': ('Non-US Debt - Developed', ProviderSource.CONVERTED,
                       'survey line is ex-US developed sovereigns; index is global incl. US, USD-hedged'),
    'LGCPTRUH Index': ('US Corporate Bonds - Core', ProviderSource.CONVERTED,
                       'US core aggregate proxies global IG hedged USD'),
    'H23059US Index': ('US Corporate Bonds - High Yield', ProviderSource.CONVERTED,
                       'US high yield proxies global HY hedged USD'),
    'H04386US Index': ('Non-US Debt - Emerging', ProviderSource.PUBLISHED, ''),
    'LF94TRUH Index': ('TIPS (Inflation-Protected)', ProviderSource.CONVERTED,
                       'US TIPS proxy global inflation-linked hedged USD'),
    'NDDUUS Index': ('US Equity - Large Cap', ProviderSource.PUBLISHED, ''),
    'MSDEXKSN Index': ('Non-US Equity - Developed', ProviderSource.CONVERTED,
                       'one survey line spans the four developed ex-US sleeves'),
    'NDDLUK Index': ('Non-US Equity - Developed', ProviderSource.CONVERTED,
                     'one survey line spans the four developed ex-US sleeves'),
    'NDDLSZ Index': ('Non-US Equity - Developed', ProviderSource.CONVERTED,
                     'one survey line spans the four developed ex-US sleeves'),
    'NDDLJN Index': ('Non-US Equity - Developed', ProviderSource.CONVERTED,
                     'one survey line spans the four developed ex-US sleeves'),
    'M1APJ Index': ('Non-US Equity - Emerging', ProviderSource.CONVERTED,
                    'index mixes EM Asia with developed Pacific; EM line is the closer proxy'),
    'M1EFZ Index': ('Non-US Equity - Emerging', ProviderSource.CONVERTED,
                    'one survey line spans both EM sleeves'),
    'MP503001 Index': ('Private Equity', ProviderSource.PUBLISHED, ''),
    'MP503008 Index': ('Private Debt', ProviderSource.PUBLISHED, ''),
    'MP503009 Index': ('Real Estate', ProviderSource.PUBLISHED, ''),
    'EHFI804 Index': (None, ProviderSource.HELD_AT_MATF,
                      'survey has no insurance-linked line'),
    'HFRIFWI Index': ('Hedge Funds', ProviderSource.PUBLISHED, ''),
    'BCOMGCTR Index': ('Commodities', ProviderSource.CONVERTED,
                       'broad commodity basket proxies gold; indicative only (paper footnote convention)'),
}


def get_horizon_survey() -> pd.DataFrame:
    """the transcribed survey averages: index = survey category, decimal returns and vols."""
    df = pd.read_csv(REFERENCE_PATH / SURVEY_FILE, index_col='category')
    if len(df.index) != 18:  # 17 asset classes + inflation
        raise ValueError(f"survey table row count changed, got {len(df.index)}")
    return df


def get_horizon_distributions() -> pd.DataFrame:
    """the survey's 10-year geometric return distributions: min/p25/p50/p75/max per category."""
    return pd.read_csv(REFERENCE_PATH / DISTRIBUTIONS_FILE, index_col='category')


def build_consensus_provider() -> pd.DataFrame:
    """the Consensus rows of the providers table over the 18-asset universe.

    Columns: provider, sleeve, total_cma_arith (decimal, NaN where held at
    MATF), source, survey_category, vintage, note. Index = tickers.
    """
    return _map_survey(get_horizon_survey(), SURVEY_VINTAGE)


def _map_survey(survey: pd.DataFrame, vintage: str) -> pd.DataFrame:
    """Map a verified survey vintage with the common published, proxy and held flags."""
    rows = {}
    for ticker, sleeve in PAPER_UNIVERSE.items():
        category, source, note = HORIZON_MAP[ticker]
        if category is not None and category not in survey.index:
            raise ValueError(f"unknown survey category, got {category!r} for {ticker!r}")
        rows[ticker] = {'provider': CONSENSUS_LABEL,
                        'sleeve': sleeve,
                        'total_cma_arith': survey.loc[category, 'arith_10y'] if category else float('nan'),
                        'source': source.value,
                        'survey_category': category or '',
                        'vintage': vintage,
                        'note': note}
    return pd.DataFrame.from_dict(rows, orient='index')


ADVISORS_2026 = 43
SURVEY_LINES_2026 = "consensus_survey_lines.csv"


def _survey_lines_2026(folder: Path) -> pd.Series:
    """Return the 2026 ten-year arithmetic averages of the survey lines in use, from the public snapshot."""
    manifest, _ = verify_manifest(snapshot_path=folder)  # every listed file, hash checked
    if SURVEY_LINES_2026 not in manifest.get("file_sha256", {}):
        raise ValueError(f"public snapshot manifest does not list {SURVEY_LINES_2026}")
    table = pd.read_csv(folder / SURVEY_LINES_2026, index_col="category")
    if list(table.columns) != ["arith_10y"] or table.index.has_duplicates:
        raise ValueError(f"public survey lines schema mismatch: {SURVEY_LINES_2026}")
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError(f"public survey lines contain non-finite values: {SURVEY_LINES_2026}")
    lines = table["arith_10y"]
    lines.attrs.update(survey_year=2026, advisors=ADVISORS_2026, source_file=SURVEY_LINES_2026,
                       sha256=manifest["file_sha256"][SURVEY_LINES_2026])
    return lines


def build_paper_consensus_2026(snapshot_path: Path) -> pd.DataFrame:
    """Build the 2026 consensus for both papers using only the verified public survey lines."""
    lines = _survey_lines_2026(snapshot_path)
    consensus = _map_survey(lines.to_frame(), "2026-01")
    if consensus.index[consensus["source"].eq("held_at_matf")].tolist() != ["EHFI804 Index"]:
        raise ValueError("Horizon 2026 mapping changed its held-at-MATF sleeves")
    consensus.attrs.update(lines.attrs)
    return consensus
