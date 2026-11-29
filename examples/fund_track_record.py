"""Render a fund factsheet from synthetic observations or one local monthly CSV.

Run the script without arguments for a deterministic four-benchmark example.
For a local market-only report, supply a CSV with the headers
`month,fund,cash,FF3.Mkt-RF` and run, for example,

    python examples/fund_track_record.py --csv monthly.csv --benchmarks CAPM \
        --unit percent --currency USD --fee-basis net --share-class "Fund I" --vintage 2025-02-14

Use ISO month-end dates, simple fund total returns, one-month cash returns and
arithmetic factor payoffs. One declared unit and currency applies to all columns.
For additional benchmarks, add the registry's panel-qualified columns, e.g.
`FF3.SMB` and `FF3.HML` for FF3. Keep FF5.SMB separate from FF3.SMB.
Blank cells are missing observations. The last selected benchmark supplies the
trailing exposures. Relative CSV paths use the configured resource directory.
Set FACTORMODELS_OUTPUT_PATH to the desired external output directory.
"""
import argparse
import csv
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd

from factormodels import (
    MonthlyReturns, attribute_track_record, fit_track_record_benchmarks, french_benchmarks,
    prepare_track_record_inputs, render_track_record_factsheet, resolve_resource_path,
)


class Locals(Enum):
    """Offline examples using the same calculation and renderer."""

    SYNTHETIC = 1
    LOCAL_CSV = 2


def synthetic_returns() -> pd.DataFrame:
    """Generate monthly decimals and a gap in momentum after the OLS warm-up."""
    rng = np.random.default_rng(204)
    months = pd.date_range("2018-01-31", periods=96, freq="ME", name="month")
    frame = pd.DataFrame(index=months)
    for factors in french_benchmarks().values():
        for panel, column in factors.values():
            name = f"{panel}.{column}"
            if name not in frame:
                frame[name] = rng.normal(.002, .025, len(months))
    frame["FF5.Mkt-RF"] = frame["FF3.Mkt-RF"]
    frame["FF5.HML"] = frame["FF3.HML"]
    frame["cash"] = .0015
    frame["fund"] = (frame["cash"] + .001 + .8 * frame["FF5.Mkt-RF"] + .25 * frame["FF5.HML"]
                     + .2 * frame["Momentum.Mom"] + rng.normal(0., .008, len(months)))
    frame.loc[months[63], "Momentum.Mom"] = np.nan
    return frame


def _read_local_csv(path: Path) -> pd.DataFrame:
    """Read only the caller's local file and preserve duplicate-month and unit checks for preparation."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
        if len(set(header)) != len(header) or "month" not in header:
            raise ValueError("CSV requires unique headers and a month column")
        stream.seek(0)
        frame = pd.read_csv(stream, dtype={"month": str})
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("month"), format="ISO8601", errors="raise"), name="month")
    return frame


def run_local(local=Locals.SYNTHETIC, *, csv_path=None, benchmarks=None, unit=None, currency=None,
                   share_class=None, fee_basis=None, vintage=None, output_path=None) -> Path:
    """Prepare, fit and render from a declared local CSV or deterministic synthetic input."""
    local = Locals(local)
    registry = french_benchmarks()
    names = list(registry) if benchmarks is None else list(benchmarks)
    if not names or len(set(names)) != len(names) or any(n not in registry for n in names):
        raise ValueError("select one or more distinct benchmark names from the French registry")
    specs = {n: registry[n] for n in names}
    if local == Locals.SYNTHETIC:
        frame = synthetic_returns()
        source, unit, currency = "Synthetic monthly returns", "decimal", "USD"
        share_class, fee_basis, vintage = "Synthetic fund · Class I", "net", frame.index[-1]
    else:
        if not all((csv_path, unit, currency, share_class, fee_basis, vintage)):
            raise ValueError("local CSV requires csv_path, unit, currency, share_class, fee_basis and vintage")
        path = resolve_resource_path(csv_path)
        frame, source = _read_local_csv(path), path.name

    def history(column, definition):
        if column not in frame:
            raise ValueError(f"missing required CSV column {column!r}")
        return MonthlyReturns(frame[column], currency, unit, definition, source, vintage)

    factors = {}
    for columns in specs.values():
        for panel, column in columns.values():
            factors[panel, column] = history(f"{panel}.{column}", "excess_return" if column == "Mkt-RF"
                                             else "long_short_payoff")
    prepared = prepare_track_record_inputs(fund=history("fund", "total_return"), cash=history("cash", "cash_return"),
                                           share_class=share_class, fee_basis=fee_basis, factors=factors,
                                           benchmarks=specs, attribution_benchmark=names[-1])
    destination = output_path or f"fund_track_record/{local.name.lower()}.html"
    return render_track_record_factsheet(fit_track_record_benchmarks(prepared), attribute_track_record(prepared),
                                         destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, help="local monthly returns file")
    parser.add_argument("--benchmarks", nargs="+", choices=list(french_benchmarks()))
    parser.add_argument("--unit", choices=["decimal", "percent"])
    parser.add_argument("--currency")
    parser.add_argument("--share-class")
    parser.add_argument("--fee-basis", choices=["net", "gross", "undisclosed"])
    parser.add_argument("--vintage", help="ISO date or timestamp of the supplied file")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        print(run_local(Locals.LOCAL_CSV if args.csv else Locals.SYNTHETIC, csv_path=args.csv,
                             benchmarks=args.benchmarks, unit=args.unit, currency=args.currency,
                             share_class=args.share_class, fee_basis=args.fee_basis, vintage=args.vintage,
                             output_path=args.output))
    except ValueError as error:
        parser.error(str(error))
