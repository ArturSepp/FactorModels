"""The paper's pinned Horizon 2026 consensus, with the shared 2025 API left unchanged.

The source is Horizon Actuarial Services' August 2026 survey: Exhibit 17
arithmetic ten-year USD total returns and Exhibit 20 geometric ten-year
cross-advisor distributions. There are 43 advisors. The source PDF SHA256 is
recorded below; only the transcribed CSVs are required at runtime.

The common mapping and provider metadata are reused from cma_data.consensus.
Every published or converted return is explicitly replaced by the 2026 value;
the shared module's globals and the frozen MATF calibration are never changed.

A public checkout carries the survey lines in use, consensus_survey_lines.csv of
the public snapshot, instead of the full transcriptions. build_consensus_provider()
then reads that file, whose hash the snapshot manifest records, and builds the same
provider frame from the shared sleeve mapping.
"""
import hashlib
from io import BytesIO

import numpy as np
import pandas as pd

from local_path import PUBLIC_SNAPSHOT, get_cma_data_path, get_snapshot_path, load_cma_data

SURVEY_YEAR = 2026
SURVEY_ADVISORS = 43
SURVEY_VINTAGE = "2026-01"
SOURCE_PDF = "Rpt_CMA_Survey_2026_v0826.pdf"
SOURCE_PDF_SHA256 = "3adcebd34d7ff3f9e3bb6d751594115baade0d0865a76fab4b02300ed37d7973"
SURVEY_FILE = "horizon_actuarial_2026_average_assumptions.csv"
DISTRIBUTIONS_FILE = "horizon_actuarial_2026_distributions_10y.csv"
SOURCE_SHA256 = {
    SURVEY_FILE: "c8baa1886e14cd3617e3bf3d86122f0f4857bd2371ca11d6da7a478508426d4b",
    DISTRIBUTIONS_FILE: "1f7b9b27d8b3814b5ec6aea464f672b8af8a051a83c4a8b40e94259923f43134",
}
REFERENCE_PATH = get_cma_data_path() / "reference"
PUBLIC_SURVEY_FILE = "consensus_survey_lines.csv"  # survey lines in use, inside the public snapshot


def _read_verified_table(file_name: str, columns: list[str]) -> pd.DataFrame:
    """Read the exact reviewed transcription, then check its schema and values."""
    raw = (REFERENCE_PATH / file_name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256[file_name]:
        raise ValueError(f"Horizon 2026 source hash mismatch: {file_name}")
    table = pd.read_csv(BytesIO(raw), index_col="category")
    expected_categories = load_cma_data().get_horizon_survey().index
    if (not table.index.equals(expected_categories) or table.index.has_duplicates
            or list(table.columns) != columns):
        raise ValueError(f"Horizon 2026 source schema mismatch: {file_name}")
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError(f"Horizon 2026 source contains non-finite values: {file_name}")
    table.attrs.update(survey_year=SURVEY_YEAR, advisors=SURVEY_ADVISORS,
                       source_file=file_name, sha256=SOURCE_SHA256[file_name])
    return table


def get_horizon_survey() -> pd.DataFrame:
    """Return the pinned 2026 averages in decimal annual total returns and vols."""
    table = _read_verified_table(
        SURVEY_FILE, ["arith_10y", "geom_10y", "arith_20y", "geom_20y", "stdev"])
    if ((table["arith_10y"] < table["geom_10y"]).any()
            or (table["arith_20y"] < table["geom_20y"]).any()
            or (table["stdev"] < 0.0).any()):
        raise ValueError("Horizon 2026 source violates return/volatility ordering")
    return table


def get_horizon_distributions() -> pd.DataFrame:
    """Return 2026 geometric ten-year advisor quantiles, not arithmetic CMAs."""
    table = _read_verified_table(
        DISTRIBUTIONS_FILE, ["min", "p25", "p50", "p75", "max"])
    if (np.diff(table.to_numpy(), axis=1) < 0.0).any():
        raise ValueError("Horizon 2026 distribution quantiles are not ordered")
    return table


def get_public_survey_lines() -> pd.Series:
    """Return the 2026 ten-year arithmetic averages of the survey lines in use, from the public snapshot."""
    folder = get_snapshot_path(PUBLIC_SNAPSHOT)
    manifest, _ = load_cma_data().verify_manifest(snapshot_path=folder)  # every listed file, hash checked
    if PUBLIC_SURVEY_FILE not in manifest.get("file_sha256", {}):
        raise ValueError(f"public snapshot manifest does not list {PUBLIC_SURVEY_FILE}")
    table = pd.read_csv(folder / PUBLIC_SURVEY_FILE, index_col="category")
    if list(table.columns) != ["arith_10y"] or table.index.has_duplicates:
        raise ValueError(f"public survey lines schema mismatch: {PUBLIC_SURVEY_FILE}")
    if not np.isfinite(table.to_numpy(dtype=float)).all():
        raise ValueError(f"public survey lines contain non-finite values: {PUBLIC_SURVEY_FILE}")
    lines = table["arith_10y"]
    lines.attrs.update(survey_year=SURVEY_YEAR, advisors=SURVEY_ADVISORS, source_file=PUBLIC_SURVEY_FILE,
                       sha256=manifest["file_sha256"][PUBLIC_SURVEY_FILE])
    return lines


def _build_public_consensus_provider() -> pd.DataFrame:
    """The provider frame of build_consensus_provider() from the public survey lines and the shared mapping."""
    cma_data = load_cma_data()
    lines = get_public_survey_lines()
    rows = {}
    for ticker, sleeve in cma_data.PAPER_UNIVERSE.items():
        category, source, note = cma_data.HORIZON_MAP[ticker]
        if category is not None and category not in lines.index:
            raise ValueError(f"survey line absent from {PUBLIC_SURVEY_FILE}, got {category!r} for {ticker!r}")
        rows[ticker] = {"provider": cma_data.CONSENSUS_LABEL,
                        "sleeve": sleeve,
                        "total_cma_arith": lines[category] if category else float("nan"),
                        "source": source.value,
                        "survey_category": category or "",
                        "vintage": SURVEY_VINTAGE,
                        "note": note}
    consensus = pd.DataFrame.from_dict(rows, orient="index")
    if consensus.index[consensus["source"].eq("held_at_matf")].tolist() != ["EHFI804 Index"]:
        raise ValueError("Horizon 2026 mapping changed its held-at-MATF sleeves")
    consensus.attrs.update(lines.attrs)
    return consensus


def build_consensus_provider() -> pd.DataFrame:
    """Build the paper's 2026 return vector while preserving the shared sleeve mapping."""
    if not (REFERENCE_PATH / SURVEY_FILE).exists():
        # public checkout: the transcription is private, the survey lines in use are public
        return _build_public_consensus_provider()
    survey = get_horizon_survey()
    # Reuse cma_data's reviewed map, source flags and provider schema. The 2025
    # numerical values below are temporary metadata-template values only.
    consensus = load_cma_data().build_consensus_provider().copy(deep=True)
    held = consensus["source"].eq("held_at_matf")
    if consensus.index[held].tolist() != ["EHFI804 Index"]:
        raise ValueError("Horizon 2026 mapping changed its held-at-MATF sleeves")
    categories = consensus.loc[~held, "survey_category"]
    values = categories.map(survey["arith_10y"])
    if values.isna().any():
        raise ValueError("Horizon 2026 mapping contains an unknown survey category")
    consensus.loc[~held, "total_cma_arith"] = values
    consensus.loc[held, "total_cma_arith"] = np.nan
    consensus["vintage"] = SURVEY_VINTAGE
    consensus.attrs.update(survey_year=SURVEY_YEAR, advisors=SURVEY_ADVISORS,
                           source_file=SURVEY_FILE, sha256=SOURCE_SHA256[SURVEY_FILE])
    return consensus
