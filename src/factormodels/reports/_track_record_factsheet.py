"""Render a completed fund track record as one portable HTML document.

Purpose: Show benchmark sensitivity and explain realised returns using opening exposures.
Inputs: Completed comparison and attribution results for the same share class and calendar.
Outputs: An atomically replaced UTF-8 factsheet with an embedded chart and printable evidence.
Units: Monthly return decimals are displayed as percentages. Annual figures use the fitted result conventions.
Conditioning: Only prepared estimates and availability decisions enter the report.
Ownership: FM owns the layout and output lifecycle. QIS supplies plot formatting.
"""
from __future__ import annotations

from base64 import b64encode
from collections.abc import Iterable
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import pandas as pd
from qis.plots.utils import set_ax_ticks_format, set_spines

from factormodels.analytics._track_record_results import TrackRecordAttribution, TrackRecordComparison
from factormodels.utils.local_path import resolve_output_path

__all__ = ["render_track_record_factsheet"]

_CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f4f5f1;color:#192e31;font:16px/1.5 'Source Sans 3','Segoe UI',Arial,sans-serif}
main{max-width:980px;margin:2rem auto;padding:2.6rem 3.6rem;background:white;border-top:5px solid #12675e}
header{border-bottom:1px solid #b6c9c4;padding-bottom:1.1rem}
.mast{display:flex;justify-content:space-between;gap:1em;color:#325950;font-weight:600;font-size:.9em}
h1,h2{font-family:'STIX Two Text',Georgia,serif;font-weight:normal;line-height:1.15}
h1{font-size:2.6em;margin:.52em 0 .15em}
h2{font-size:1.7em;margin:1em 0 .3em}
p{margin:.4em 0 .8em}
h1,h2,th,td,p,summary{overflow-wrap:anywhere}
.lead{font-size:1.15em;margin:.5em 0 0}
.meta,figcaption{color:#475d60;font-size:.91em}
figure{margin:1em 0}
img{display:block;width:100%;height:auto}
table{width:100%;border-collapse:collapse;font-size:.9em;font-variant-numeric:tabular-nums}
caption{text-align:left;font-weight:650;color:#284b47;padding:.75em 0 .3em}
th,td{text-align:left;vertical-align:top;padding:.42em .5em;border-bottom:1px solid #d9e1dd}
thead th{color:#23433e;background:#e8f0ed}
tbody th{font-weight:550}
.scroll{overflow-x:auto;margin-bottom:.7em}
details{margin-top:1.6em;border-top:2px solid #326d63}
summary{cursor:pointer;font-weight:650;padding:.9em 0;color:#18544c}
summary:focus-visible{outline:2px solid #12675e;outline-offset:3px}
@media(max-width:680px){main{margin:0;padding:1.1rem}h1{font-size:2em}.mast{flex-wrap:wrap}}
@page{size:A4 portrait;margin:15mm;@bottom-right{content:counter(page) " / " counter(pages);font:9pt Arial}}
@media print{
 body,main{background:white}body{font-size:10pt}main{max-width:none;margin:0;padding:0;border:0}
 h1{font-size:25pt}h2{font-size:16pt}h2,caption,thead{break-after:avoid}
 th,td{padding:3pt 4pt}table{font-size:9pt}thead{display:table-header-group}
 tr,figure{break-inside:avoid}.scroll{overflow:visible}figure{max-width:170mm}
 details{break-before:page;margin:0;border:0}details::details-content{display:contents;content-visibility:visible}
 summary{list-style:none;font-size:14pt;padding:.4em 0;break-after:avoid}
 summary::-webkit-details-marker{display:none}
}
"""


def _value(value: object) -> str:
    """Format scalar evidence without dropping time-of-day information on releases."""
    if pd.isna(value):
        return "—"
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat() if value == value.normalize() else value.isoformat(sep=" ")
    return str(value)


def _pct(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.2%}"


def _number(value: float) -> str:
    return "—" if pd.isna(value) else f"{value:.4f}"


def _status(value: str) -> str:
    return value.replace("_", " ")


def _table(caption: str, headers: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    """Escape every data cell and label, including factor names used as column headings."""
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = []
    for first, *rest in rows:
        cells = "".join(f"<td>{escape(_value(cell))}</td>" for cell in rest)
        body.append(f'<tr><th scope="row">{escape(_value(first))}</th>{cells}</tr>')
    return (f'<div class="scroll"><table><caption>{escape(caption)}</caption><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _draw_attribution(ax: Axes, monthly: pd.DataFrame) -> None:
    """Keep every calendar row in the path, including missing and isolated observations."""
    # The supported QIS plot_time_series versions can join across NaNs through seaborn.
    for column, label, color, style in [
        ("explained_excess", "Explained", "#146c62", "-"), ("unexplained_excess", "Unexplained", "#9a471b", "--")
    ]:
        ax.plot(monthly.index, monthly[column], label=label, color=color, ls=style, lw=1.4, marker=".", ms=3.4)
    # Include the warm-up and terminal gaps even when all eligible observations are in the middle.
    if len(monthly) > 1:
        ax.set_xlim(monthly.index[0], monthly.index[-1])
    else:
        ax.set_xlim(monthly.index[0] - pd.Timedelta(days=15), monthly.index[0] + pd.Timedelta(days=15))
    dates = mdates.AutoDateLocator(minticks=3, maxticks=8)
    ax.xaxis.set_major_locator(dates)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(dates))
    set_ax_ticks_format(ax=ax, yvar_format="{:.1%}", fontsize=9)
    set_spines(ax=ax, left_spine=False)
    ax.grid(axis="y", color="#dbe4df", lw=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, fontsize=9)


def _chart(monthly: pd.DataFrame) -> str:
    """Encode a local PNG and release the figure even if plotting or encoding fails."""
    with plt.rc_context({"text.usetex": False, "font.family": "DejaVu Sans"}):
        fig, ax = plt.subplots(figsize=(8, 2.65), layout="constrained")
        try:
            _draw_attribution(ax, monthly)
            with BytesIO() as buf:
                fig.savefig(buf, format="png", dpi=150, facecolor="white")
                encoded = b64encode(buf.getvalue()).decode("ascii")
        finally:
            plt.close(fig)
    return (f'<figure><img src="data:image/png;base64,{encoded}" '
            'alt="Monthly explained and unexplained excess returns plotted on the same percentage scale.">'
            '<figcaption>Monthly excess returns. Gaps mark months without eligible attribution. '
            'The monthly figures are available in the statistical details.</figcaption></figure>')


def _comparison(result: TrackRecordComparison) -> tuple[str, str]:
    """Build the lead and comparison panel in the configured benchmark order."""
    summary = result.summary
    confidence = f"{result.alpha_confidence_level:.0%}"
    descriptions, rows = [], []
    for name, fit in summary.iterrows():
        alpha = _pct(fit.alpha_annual)
        reason = _status(fit.status)
        descriptions.append(f"{alpha} under {name}" if fit.status == "ok" else
                            f"unavailable under {name} ({reason})")
        interval = (f"{_pct(fit.alpha_lower_annual)} to {_pct(fit.alpha_upper_annual)}"
                    if pd.notna(fit.alpha_lower_annual) and pd.notna(fit.alpha_upper_annual) else
                    _status(fit.alpha_interval_status))
        r2 = _pct(fit.adjusted_r_squared) if pd.notna(fit.adjusted_r_squared) else _status(fit.r_squared_status)
        rows.append((name, alpha, interval, r2, _pct(fit.residual_volatility_annual)))
    common = int(result.sample["included"].sum())
    estimates = " and ".join(filter(None, [", ".join(descriptions[:-1]), descriptions[-1]]))
    lead = f"Across {common} common months, estimated annual alpha was {estimates}."
    table = _table("Same-sample estimates", ["Benchmark", "Annual alpha", f"{confidence} HAC interval",
                                              "Adjusted R²", "Annual residual volatility"], rows)
    panel = (f"<h2>Benchmark comparison</h2><p>{common} of {len(result.sample)} requested months were usable. "
             f"Intervals are pointwise, using a normal approximation and Newey-West standard errors.</p>{table}")
    return escape(lead), panel


def _details(c: TrackRecordComparison, a: TrackRecordAttribution) -> str:
    """Arrange auditable evidence into narrow tables that paginate with repeated headers."""
    parts = ['<details><summary>Statistical details and monthly evidence</summary>',
             '<h2>Fit diagnostics and inputs</h2>',
             f'<p>Fits require {c.min_months} common observations. Annual alpha is 12 times the monthly intercept. '
             'Annual residual volatility is the residual standard deviation with fitted degrees of freedom '
             'multiplied by the square root of 12.</p>']
    parts.append(_table("Benchmark fit diagnostics", ["Benchmark", "Status", "First used", "Last used", "Months",
                                                      "HAC lags (months)", "Annual alpha SE"],
                        ((n, _status(f.status), f.first_used, f.last_used, f.common_months, f.hac_lags,
                          _pct(f.alpha_hac_se_annual)) for n, f in c.summary.iterrows())))
    parts.append(_table("Factor coefficients", ["Benchmark", "Factor", "Beta", "HAC standard error"],
                        ((n, k, _number(r.beta), _number(r.hac_se)) for (n, k), r in c.coefficients.iterrows())))
    sources = [(name, r.source, r.definition, r.input_unit, r.currency, r.vintage)
               for name, r in c.return_definitions.iterrows()]
    parts.append(_table("Fund and cash inputs", ["Input", "Source", "Definition", "Input unit", "Currency", "Vintage"],
                        sources))
    parts.append(_table("Factor definitions", ["Benchmark / factor", "Panel / column", "Source", "Definition",
                                               "Input unit", "Currency", "Vintage"],
                        ((f"{n} / {k}", f"{r.panel} / {r.column}", r.source, r.definition, r.input_unit, r.currency,
                          r.vintage) for (n, k), r in c.coefficients.iterrows())))
    parts.append("<p>Fund excess return is fund total return less cash. A funded total-return factor also has cash "
                 "subtracted before fitting. All displayed returns are arithmetic percentages.</p>")
    parts.append("<h2>Monthly evidence</h2>")
    parts.append(_table("Monthly returns", ["Month", "Fund total", "Cash", "Fund excess", "Explained", "Unexplained"],
                        ((m, *map(_pct, row)) for m, *row in a.monthly[
                            ["fund", "cash", "fund_excess", "explained_excess", "unexplained_excess"]
                        ].itertuples(name=None))))
    for title, quantity, frame, formatter in [("Factor contributions", "contribution", a.contributions, _pct),
                                              ("Opening betas", "beta", a.opening_betas, _number)]:
        # Break wide caller-defined models horizontally into printable tables; repeat the month in each.
        for start in range(0, len(frame.columns), 4):
            subset = frame.iloc[:, start:start + 4]
            headers = ["Month", *(f"{factor} {quantity}" for factor in subset)]
            parts.append(_table(title, headers,
                                ((m, *map(formatter, row)) for m, *row in subset.itertuples(name=None))))
    parts.append(_table("Month selection", ["Month", "Comparison included", "Missing comparison inputs", "Attribution"],
                        ((m, "Yes" if r.included else "No", ", ".join(
                            " / ".join(key) if isinstance(key, tuple) else key for key in r.missing_inputs) or "—",
                          _status(a.ledger.at[m, "status"])) for m, r in c.sample.iterrows())))
    if a.benchmark is not None:
        parts.append(_table("Opening fit and publication", ["Month", "Decision time", "Fit cutoff", "Available at",
                                                           "Fit age (days)", "Fit status"],
                            ((m, r.opening_at, r.fit_cutoff, r.available_at, r.fit_age_days, _status(r.fit_status))
                             for m, r in a.ledger.iterrows())))
        if a.ledger["training_months"].notna().any() or a.ledger["training_vintage"].notna().any():
            training = a.ledger[["training_vintage", "last_training_month", "training_months"]]
            training_headers = ["Month", "Input vintage", "Last training month", "Training months"]
            parts.append(_table("Training history", training_headers, training.itertuples(name=None)))
    return "".join(parts) + "</details>"


def render_track_record_factsheet(comparison: TrackRecordComparison, attribution: TrackRecordAttribution,
                                  output_path: str | Path) -> Path:
    """Write a standalone factsheet from completed estimates and opening-exposure attribution.

    Args:
        comparison: Same-sample benchmark comparison with coefficient and source evidence.
        attribution: Attribution for the same share class, currency, fee basis and report calendar.
            A result with no designated benchmark or no eligible months retains its coverage reasons.
        output_path: HTML filename, absolute or relative to the configured output root.

    Returns:
        Resolved path of the completed UTF-8 document.
    """
    c, a = comparison, attribution
    grid = c.sample.index
    if ((c.share_class, c.currency, c.fee_basis) != (a.share_class, a.currency, a.fee_basis)
            or not c.sample["included"].equals(a.ledger["comparison_included"])
            or not all(frame.index.equals(grid) for frame in (a.monthly, a.contributions, a.opening_betas))
            or (a.benchmark is not None and a.benchmark not in c.summary.index)):
        raise ValueError("comparison and attribution must describe the same fund, calendar and comparison sample")
    target = resolve_output_path(output_path)
    if target.suffix.lower() != ".html":
        raise ValueError("output_path must have the .html extension")
    lead, benchmarks = _comparison(c)
    title = escape(c.share_class)
    covered = a.covered_months
    attribution_panel = f"<h2>Point-in-time attribution</h2><p>{covered} of {len(grid)} months were attributable."
    if a.benchmark is not None:
        attribution_panel += f" Opening exposures use {escape(a.benchmark)}."
    if covered:
        attribution_panel += (f" The annualised mean unexplained excess return was "
                              f"<strong>{_pct(a.annualised_unexplained_mean)}</strong>.")
    convention = a.availability_convention.replace("; ", ", ")
    attribution_panel += f'</p><p class="meta">{escape(convention[:1].upper() + convention[1:])}.</p>'
    if a.benchmark is not None:
        attribution_panel += (f'<p class="meta">{escape(a.estimator)} · {escape(a.source)} · '
                              f'{escape(a.fit_window)}. The prior month-end decision supplies each '
                              'opening beta. Unexplained return includes any intercept and residual.</p>')
    if covered:
        attribution_panel += _chart(a.monthly)
    else:
        reasons = ", ".join(f"{_status(k)} ({n} months)" for k, n in a.ledger["status"].value_counts().items())
        attribution_panel += f"<p>Attribution unavailable: {escape(reasons)}.</p>"
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>{title} · Fund track record</title><style>{_CSS}</style></head><body><main>
<header><div class="mast"><span>FactorModels · Fund track record</span>
<span>{grid[0]:%b %Y} – {grid[-1]:%b %Y}</span></div><h1>{title}</h1>
<div class="meta">{escape(c.currency)} · Fee basis: {escape(c.fee_basis)}</div><p class="lead">{lead}</p></header>
{benchmarks}{attribution_panel}{_details(c, a)}</main></body></html>"""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", prefix=".fm-report-", suffix=".html",
                                dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(document)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target
