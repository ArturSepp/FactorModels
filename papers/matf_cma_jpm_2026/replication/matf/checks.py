"""Check the actual saved panels against the public calibration without rewriting references."""
import math
from typing import Dict, List

import pandas as pd

from .inputs import ROOT

EXPECTED = ROOT / "expected"
KEYS = ["panel", "row", "column"]


def long_format(panels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack named frames into panel, row, column, value; values keep their full precision."""
    records: List[dict] = []
    for panel, frame in panels.items():
        frame = frame.to_frame() if isinstance(frame, pd.Series) else frame
        for row, values in frame.iterrows():
            for column, value in values.items():
                records.append({'panel': panel, 'row': str(row), 'column': str(column), 'value': value})
    return pd.DataFrame.from_records(records, columns=['panel', 'row', 'column', 'value'])


def compare(reference, actual, tolerance):
    """Match keys exactly and reject nonfinite comparisons, even after a finite gap."""
    for table in (reference, actual):
        if table.duplicated(KEYS).any():
            raise ValueError("Duplicate reference or result key")
    if not reference[KEYS].equals(actual[KEYS]):
        raise ValueError("Missing, unexpected or reordered panel, row or column")
    maximum = 0.
    for i, (expected, got) in enumerate(zip(reference.value, actual.value)):
        try:
            want = float(expected)
        except ValueError:
            if expected != got:
                raise ValueError(f"Text mismatch at row {i}: {expected!r} vs {got!r}")
            continue
        value = float(got)
        gap = abs(want - value)
        if not math.isfinite(gap) or gap > tolerance:
            raise ValueError(f"Numeric mismatch at row {i}: {expected} vs {got}, tolerance {tolerance}")
        maximum = max(maximum, gap)
    return maximum


def common_panels(key, rows):
    """Project the saved licensed CSV onto the released subset, retaining row order."""
    if key == "1":
        return rows.loc[~rows.column.isin(list("ABCD"))]
    if key in {"2", "S2"}:
        return rows.loc[rows.row.isin(["MATF", "Consensus"])]
    if key == "S1":
        return rows.loc[rows.column != "share_B"]
    if key == "S3":
        return rows.loc[rows.column != "empirical_sr"]
    return rows


def verify(run, selected, frames, manifest):
    """Write all frames and compare the public subset using the declared tolerances."""
    if frames.keys() != selected.keys() - {"9"}:
        raise ValueError(f"Incomplete result panels: {frames.keys() ^ (selected.keys() - {'9'})}")
    rows = []
    for key, panels in frames.items():
        reference = selected[key].reference
        stem = reference or {"8": "ex08_factor_returns", "S8": "s8_factor_performance"}[key]
        path = run.tables / f"{stem}.csv"
        long_format(panels).to_csv(path, index=False, lineterminator="\n")
        if not reference:
            continue
        expected = pd.read_csv(EXPECTED / path.name, dtype=str, keep_default_na=False)
        actual = pd.read_csv(path, dtype=str, keep_default_na=False)
        if run.full:
            actual = common_panels(key, actual).reset_index(drop=True)
        tolerance = 1e-12
        if key in {"1", "6"}:
            tolerance = 4e-5 if run.full else 1e-6
        try:
            gap = compare(expected, actual, tolerance)
        except ValueError as exc:
            raise ValueError(f"Exhibit {key}: {exc}") from exc
        rows.append(dict(exhibit=key, cells=len(expected), max_abs_gap=gap, tolerance=tolerance))
    if rows:
        pd.DataFrame(rows).to_csv(run.checks / "comparison.csv", index=False)
    manifest.update(tables_checked=len(rows), cells_checked=sum(row["cells"] for row in rows))
