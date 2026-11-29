"""Acceptance checks for the portable, printable report and both supplied-data examples."""
from base64 import b64decode
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
import runpy
import shutil
import socket
import subprocess
from xml.etree.ElementTree import TreeBuilder

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import qis

import factormodels as fm
from factormodels import (
    MonthlyReturns, RollingFactorModel, SnapshotHistory, attribute_track_record, fit_track_record_benchmarks,
    prepare_track_record_inputs, snapshot_from_moments,
)
from factormodels.reports import _track_record_factsheet as sheet


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/fund_track_record.py"
FUND = 'Fund <img src="//example.invalid/x"> & "A"'
FACTOR = "<script>bad()</script>"


class Document(HTMLParser):
    """Use the standard library to inspect decoded table cells and resource attributes."""

    def __init__(self, path):
        super().__init__()
        self.tree = TreeBuilder()
        self.feed(path.read_text(encoding="utf-8"))
        self.close()
        self.root = self.tree.close()

    def handle_starttag(self, tag, attrs):
        self.tree.start(tag, dict(attrs))
        if tag in {"meta", "img", "link", "br", "input"}:
            self.tree.end(tag)

    def handle_endtag(self, tag):
        self.tree.end(tag)

    def handle_data(self, data):
        self.tree.data(data)

    def rows(self, caption):
        table = self.root.find(f".//table[caption='{caption}']")
        return [[cell.text for cell in row] for row in table.findall("./tbody/tr")]


@pytest.fixture
def example():
    return runpy.run_path(str(EXAMPLE))


@pytest.fixture
def inputs(example):
    frame = example["synthetic_returns"]()

    def history(col, kind):
        return MonthlyReturns(frame[col], "USD", "decimal", kind, "source <archive>", frame.index[-1])

    return dict(fund=history("fund", "total_return"), cash=history("cash", "cash_return"), share_class=FUND,
                fee_basis="net", benchmarks={"Market": {"Mkt": ("Panel", "M")},
                                             "Extended & value": {"Mkt": ("Panel", "M"), FACTOR: ("Panel", "S")}},
                factors={("Panel", "M"): history("FF3.Mkt-RF", "excess_return"),
                         ("Panel", "S"): history("Momentum.Mom", "long_short_payoff")},
                attribution_benchmark="Extended & value")


@pytest.fixture
def results(inputs):
    data = prepare_track_record_inputs(**inputs)
    return fit_track_record_benchmarks(data), attribute_track_record(data)


def percent(value):
    return "—" if pd.isna(value) else f"{value:.2%}"


def test_public_track_record_workflow(inputs):
    names = {"MonthlyReturns", "SnapshotHistory", "PreparedTrackRecord", "TrackRecordComparison",
             "TrackRecordAttribution", "french_benchmarks", "prepare_track_record_inputs",
             "fit_track_record_benchmarks", "attribute_track_record", "render_track_record_factsheet"}
    assert names <= set(fm.__all__)
    data = fm.prepare_track_record_inputs(**inputs)
    assert isinstance(data, fm.PreparedTrackRecord)
    assert isinstance(fm.fit_track_record_benchmarks(data), fm.TrackRecordComparison)
    assert isinstance(fm.attribute_track_record(data), fm.TrackRecordAttribution)
    assert fm.render_track_record_factsheet is sheet.render_track_record_factsheet


def test_metrics_evidence_and_escaping(results, tmp_path, monkeypatch):
    c, a = results
    monkeypatch.setenv("FACTORMODELS_OUTPUT_PATH", str(tmp_path))

    def forbid_network(*args, **kwargs):
        pytest.fail("rendering tried to connect to the network")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    saved = a.monthly.copy()
    figures = plt.get_fignums()
    dest = sheet.render_track_record_factsheet(c, a, "fund/sheet.html")
    assert dest == tmp_path / "fund/sheet.html"
    doc = Document(dest)
    assert doc.root.find(".//h1").text == FUND
    assert doc.root.find(".//script") is None and doc.root.find(".//link") is None
    images = doc.root.findall(".//img")
    assert len(images) == 1 and images[0].get("alt")
    prefix, data = images[0].get("src").split(",", 1)
    assert prefix == "data:image/png;base64" and b64decode(data, validate=True).startswith(b"\x89PNG\r\n\x1a\n")
    assert [row[:5] for row in doc.rows("Same-sample estimates")] == [
        [name, percent(r.alpha_annual), f"{percent(r.alpha_lower_annual)} to {percent(r.alpha_upper_annual)}",
         percent(r.adjusted_r_squared), percent(r.residual_volatility_annual)] for name, r in c.summary.iterrows()]
    assert doc.rows("Factor coefficients")[-1] == ["Extended & value", FACTOR,
        f"{c.coefficients.loc[('Extended & value', FACTOR), 'beta']:.4f}",
        f"{c.coefficients.loc[('Extended & value', FACTOR), 'hac_se']:.4f}"]
    assert all(row[2] == "source <archive>" for row in doc.rows("Factor definitions"))
    assert doc.root.find(".//strong").text == percent(a.annualised_unexplained_mean)
    assert doc.rows("Monthly returns") == [[m.date().isoformat(), *map(percent, vals)]
                                            for m, *vals in a.monthly.itertuples(name=None)]
    assert doc.rows("Factor contributions") == [[m.date().isoformat(), *map(percent, vals)]
                                                 for m, *vals in a.contributions.itertuples(name=None)]
    assert doc.rows("Month selection")[63] == ["2023-04-30", "No", "Panel / S", "missing realised inputs"]
    assert doc.rows("Opening fit and publication")[-1][1:4] == ["2025-11-30"] * 3
    assert doc.rows("Training history")[-1][2] == "2025-11-30"
    pd.testing.assert_frame_equal(a.monthly, saved)
    assert plt.get_fignums() == figures


def test_chart_preserves_calendar_gaps_and_isolated_months(results):
    _, a = results
    monthly = a.monthly.copy()
    monthly.loc[monthly.index[[66, 68]], ["explained_excess", "unexplained_excess"]] = np.nan
    fig, ax = plt.subplots()
    try:
        sheet._draw_attribution(ax, monthly)
        for line, col in zip(ax.lines, ["explained_excess", "unexplained_excess"], strict=True):
            pd.testing.assert_index_equal(pd.DatetimeIndex(line.get_xdata()), monthly.index, check_names=False)
            np.testing.assert_allclose(line.get_ydata(), monthly[col], equal_nan=True)
            assert line.get_marker() == "."
    finally:
        plt.close(fig)


def test_unavailable_models_and_attribution(inputs, tmp_path):
    data = prepare_track_record_inputs(**{**inputs, "attribution_benchmark": None}, end="2018-04-30")
    c, a = fit_track_record_benchmarks(data), attribute_track_record(data)
    doc = Document(sheet.render_track_record_factsheet(c, a, tmp_path / "short.html"))
    lead = doc.root.find(".//p[@class='lead']").text
    assert "Across 4 common months" in lead and "unavailable under Market (insufficient observations)" in lead
    assert doc.rows("Same-sample estimates")[0][1] == "—"
    assert doc.root.find(".//img") is None
    assert "no attribution benchmark" in " ".join(doc.root.itertext()).lower()
    assert len(doc.rows("Monthly returns")) == 4


def test_displays_actual_snapshot_publication_and_first_eligible_month(inputs, tmp_path):
    cutoff = pd.Timestamp("2017-12-22")
    factors = ["Mkt", FACTOR]
    snapshot = snapshot_from_moments(
        pd.DataFrame([[.7, .2]], index=[FUND], columns=factors),
        pd.DataFrame(np.eye(2), index=factors, columns=factors), pd.Series([.001], index=[FUND]), date=cutoff,
        factor_return_types=dict.fromkeys(factors, qis.ReturnTypes.DIFFERENCE),
        provenance={"asset_return_type": "simple_payoff", "reference_ccy": "USD"})
    archive = SnapshotHistory(RollingFactorModel({cutoff: snapshot}), {cutoff: "2018-01-10 17:03:19"},
                              "Supplied OLS", "Quarterly archive", "60 months", "USD", "excess_return")
    data = prepare_track_record_inputs(**inputs, snapshots=archive, end="2018-03-31")
    doc = Document(sheet.render_track_record_factsheet(fit_track_record_benchmarks(data), attribute_track_record(data),
                                                       tmp_path / "snapshots.html"))
    rows = doc.rows("Opening fit and publication")
    assert rows[0][-1] == "no snapshot available"
    assert rows[1] == ["2018-02-28", "2018-01-31", "2017-12-22", "2018-01-10 17:03:19", "40", "ok"]
    assert doc.rows("Opening betas")[1][1:] == ["0.7000", "0.2000"]
    assert "Quarterly archive" in " ".join(doc.root.itertext())


@pytest.mark.parametrize("failure", ["plot", "replace"])
def test_failure_preserves_existing_report_and_closes_figures(results, tmp_path, monkeypatch, failure):
    dest = tmp_path / "report.html"
    dest.write_bytes(b"previous complete report")
    figures = plt.get_fignums()

    def fail(*args, **kwargs):
        raise OSError("simulated output failure")

    if failure == "plot":
        monkeypatch.setattr(sheet, "_draw_attribution", fail)
    else:
        monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError, match="simulated"):
        sheet.render_track_record_factsheet(*results, dest)
    assert list(tmp_path.iterdir()) == [dest] and dest.read_bytes() == b"previous complete report"
    assert plt.get_fignums() == figures


def test_rejects_mismatched_results_before_writing(results, tmp_path):
    c, a = results
    for other in (replace(a, currency="EUR"), replace(a, ledger=a.ledger.iloc[1:])):
        with pytest.raises(ValueError, match="same fund, calendar"):
            sheet.render_track_record_factsheet(c, other, tmp_path / "mismatch.html")
    with pytest.raises(ValueError, match="extension"):
        sheet.render_track_record_factsheet(c, a, tmp_path / "report.pdf")
    assert not list(tmp_path.iterdir())


def test_csv_and_synthetic_examples_agree_after_declared_unit_conversion(example, tmp_path, monkeypatch):
    monkeypatch.setenv("FACTORMODELS_RESOURCE_PATH", str(tmp_path))
    monkeypatch.setenv("FACTORMODELS_OUTPUT_PATH", str(tmp_path / "reports"))
    run = example["run_local"]
    synthetic = Document(run(1))
    frame = example["synthetic_returns"]()
    (100 * frame).to_csv(tmp_path / "returns.csv")
    options = dict(csv_path="returns.csv", share_class="Local share class", fee_basis="net", unit="percent",
                   currency="USD", vintage="2026-01-02")
    local = Document(run(2, **options))
    assert local.root.find(".//h1").text == "Local share class"
    for caption in ("Same-sample estimates", "Factor coefficients", "Month selection", "Monthly returns"):
        assert local.rows(caption) == synthetic.rows(caption)
    assert local.rows("Fund and cash inputs")[0] == ["fund", "returns.csv", "total_return", "percent", "USD",
                                                     "2026-01-02"]
    with pytest.raises(ValueError, match="unit"):
        run(2, **{**options, "unit": None})
    frame[["fund", "cash", "FF3.Mkt-RF"]].to_csv(tmp_path / "returns.csv")
    assert Document(run(2, **options, benchmarks=["CAPM"])).rows("Same-sample estimates")[0][0] == "CAPM"
    with pytest.raises(ValueError, match="FF3.SMB"):
        run(2, **options, benchmarks=["FF3"])


def test_moved_file_offline_browser_and_print(example, tmp_path):
    """Run with Node Playwright and a Chromium install or CHROME_BIN. Poppler checks printed text."""
    node = shutil.which("node")
    if not node:
        pytest.skip("browser acceptance requires Node with Playwright")
    original = example["run_local"](1, output_path=tmp_path / "original.html")
    portable = tmp_path / "empty"
    portable.mkdir()
    moved = original.replace(portable / "moved.html")
    pdf = tmp_path / "preview.pdf"
    run = subprocess.run([node, str(Path(__file__).with_name("track_record_browser.cjs")), str(moved), str(pdf)],
                         capture_output=True, text=True, timeout=90)
    if run.returncode == 77:
        pytest.skip(run.stderr.strip())
    assert run.returncode == 0, run.stderr
    assert list(portable.iterdir()) == [moved] and pdf.read_bytes().startswith(b"%PDF-")
    extractor = shutil.which("pdftotext")
    if extractor:
        layout = subprocess.check_output([extractor, "-layout", "-enc", "UTF-8", str(pdf), "-"]).decode()
        pages = [page for page in layout.split("\f") if page.strip()]
        assert len(pages) > 2 and "Point-in-time attribution" in pages[0]
        assert "Fit diagnostics and inputs" in pages[1]
        for caption in ("Factor definitions", "Monthly returns", "Factor contributions", "Month selection",
                        "Opening fit and publication", "Training history"):
            assert caption in layout
        assert "2025-12-31" in pages[-1]
