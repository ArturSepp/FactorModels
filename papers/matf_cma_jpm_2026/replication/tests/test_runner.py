"""Acceptance checks for public replication, partial results and the output boundary."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest

import run_replication as runner
from matf import checks, inputs, policy, sleeves


def public_run(destination, only=None):
    """Exercise the same selection and build as the command line."""
    context = runner.Run(destination, runner.PUBLIC, False, 1, only == "figures")
    runner.execute(context, runner.select(only, False))
    return json.loads((destination / "manifest.json").read_text(encoding="utf-8"))


def test_exhibit_inventory():
    """Each manuscript fragment has exactly one producer."""
    all_files = [f for item in runner.EXHIBITS.values() for f in item.files]
    required = {
        "construction_waterfall.PNG", "frontier_precision.pdf", "implied_premia_intervals.pdf",
        "exhibit_provider_saa.tex", "exhibit_provider_decomposition.tex", "exhibit_nine_factors.tex",
        "exhibit_admission_audit.tex", "exhibit_compliant_policy.tex", "exhibit_factor_returns.tex",
        "exhibit_residual_visibility.tex", "exhibit_interval_half_widths.tex",
        "exhibit_factor_construction.tex", "exhibit_cma_snapshot.tex", "exhibit_risk_factors_perf.tex",
        "exhibit_risk_factors_corr.tex", "exhibit_currency_conversion_usd.tex",
        "exhibit_currency_conversion_chf.tex",
    }
    assert set(all_files) == required
    assert len(runner.EXHIBITS) == 19
    assert len(all_files) == len(set(all_files)) == 17
    assert sum(f.endswith(".tex") for f in all_files) == 14
    assert set(runner.select("figures", True)) == {"4", "9", "S2"}
    assert set(runner.select(" 4,s2 ", False)) == {"4", "S2"}
    assert runner.select("9", True)["9"].files == ("frontier_precision.pdf",)
    for missing in ("9", "8", "S8", "S5", "7", "11", "", "4,"):
        with pytest.raises(ValueError):
            runner.select(missing, False)


def test_list_needs_no_scientific_imports(tmp_path):
    """The CLI index must work even when site-packages are unavailable."""
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-S", str(runner.ROOT / "run_replication.py"), "--list"],
                            capture_output=True, check=True, cwd=tmp_path)
    assert b"frontier_precision.pdf" in result.stdout
    assert not list(tmp_path.iterdir())


def test_public_and_graphics_builds(tmp_path, monkeypatch):
    """Ignore stale local overrides, generate precisely the declared files and verify actuals."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MATF_CMA_OUTPUT", str(tmp_path / "wrong"))
    monkeypatch.setenv("MATF_CMA_SOLVER", "missing")
    (tmp_path / "settings.yaml").write_text("SNAPSHOT: stale\nCMA_DATA_PATH: invalid\n")
    (tmp_path / "factor_empirical_sr.csv").write_text("stale,99\n")
    out = tmp_path / "all"
    data = public_run(out)
    assert data["solver"] == "CLARABEL" and data["status"] == "passed"
    assert (data["tables_checked"], data["cells_checked"]) == (12, 1137)
    assert len(list((out / "figures").glob("*"))) == 14
    assert not (tmp_path / "wrong").exists()
    assert data["exhibits"]["9"]["coverage"] == "licensed"
    assert data["exhibits"]["S3"]["coverage"] == "partial"
    assert data["exhibits"]["7"]["coverage"] == "inline"
    assert len(data["public_inputs"]) == 7
    assert len(data["reference_sha256"]) == 12
    assert "cma_data/consensus.py" in data["source_sha256"]
    assert not (out / "bootstrap").exists()
    chart = tmp_path / "plots"
    public_run(chart, "figures")
    assert {p.name for p in (chart / "figures").iterdir()} == {
        "construction_waterfall.PNG", "implied_premia_intervals.pdf"}
    for name in ["ex04_construction_waterfall.csv", "s2b_implied_premia.csv"]:
        assert (out / "tables" / name).read_bytes() == (chart / "tables" / name).read_bytes()
    points = pd.read_csv(chart / "tables/s2b_implied_premia.csv")
    assert set(points.forecast) == {"MATF", "Consensus"}
    assert len(points) == 12 and points.excludes.sum() == 4
    assert not points.duplicated(["factor", "forecast"]).any()
    assert (points.excludes == ~points.calibrated.between(points.lower, points.upper)).all()
    widths = pd.read_csv(out / "tables/s2_interval_half_widths.csv").set_index(["row", "column"])
    estimates = pd.read_csv(out / "tables/ex02_provider_decomposition.csv").set_index(["row", "column"])
    for p in points.itertuples():
        width = widths.at[(p.forecast, p.factor), "value"]
        estimate = estimates.at[(p.forecast, f"lambda_{p.factor}_bp"), "value"]
        np.testing.assert_allclose([(p.upper - p.lower) / 2, p.estimate, (p.upper + p.lower) / 2],
                                   [width, estimate / 10000, p.estimate], atol=1e-12, rtol=0)
    assert (out / "figures/exhibit_factor_construction.tex").read_text().count(r"\textemdash") == 11
    with pytest.raises(ValueError, match="empty"):
        public_run(out, "3")
    with pytest.raises(ValueError, match="protected"):
        public_run(runner.ROOT / "expected", "3")


def test_waterfall_labels_and_sums():
    """Keep the sleeve index in the legend and reconcile the columns independently."""
    import matplotlib.pyplot as plt

    model = inputs.load_cma_data().load_snapshot(tag=inputs.PUBLIC.name,
                                                snapshots_path=inputs.PUBLIC.parent)
    channels = sleeves.build_channels(model)
    np.testing.assert_allclose(channels.factor_implied + channels.blend + channels.admitted,
                               channels.published_excess, atol=1e-12, rtol=0)
    fig = sleeves.plot_construction_waterfall(channels, model)
    try:
        assert any(r"\hat{\beta}_i" in artist.get_text() for artist in fig.findobj()
                   if hasattr(artist, "get_text") and isinstance(artist.get_text(), str))
    finally:
        plt.close(fig)


def test_public_snapshot_tampering(tmp_path, monkeypatch):
    """An input change must stop the run before any manuscript file is written."""
    copy = tmp_path / "data" / runner.PUBLIC.name
    shutil.copytree(runner.PUBLIC, copy)
    with (copy / "assets.csv").open("ab") as stream:
        stream.write(b" ")
    monkeypatch.setattr(inputs, "PUBLIC", copy)
    monkeypatch.setattr(runner, "PUBLIC", copy)
    folder = tmp_path / "output"
    with pytest.raises(ValueError, match="hash mismatch"):
        public_run(folder, "4")
    assert not list((folder / "figures").iterdir())


def test_checksum_failure_recorded(tmp_path, monkeypatch):
    """The currency file lives outside the snapshot manifest and needs its own digest."""
    path = tmp_path / "currency.csv"
    path.write_text("wrong")
    monkeypatch.setattr(inputs, "CURRENCY", path)
    folder = tmp_path / "output"
    with pytest.raises(ValueError, match="checksum"):
        public_run(folder, "S10")
    assert json.loads((folder / "manifest.json").read_text())["status"] == "failed"
    assert not list((folder / "figures").iterdir())


def test_solver_failure_is_not_an_omission(tmp_path, monkeypatch):
    """An unexpected failure must abort the run and never switch solver."""
    def fail(*args, **kwargs):
        raise RuntimeError("deliberate solver failure")

    monkeypatch.setattr(policy, "solve_mandate", fail)
    with pytest.raises(RuntimeError, match="Exhibit 6: deliberate solver"):
        public_run(tmp_path / "failed", "6")


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "0.5", ""])
def test_verifier_rejects_bad_cells(bad):
    """One invalid value cannot hide behind an earlier valid cell."""
    reference = pd.DataFrame([["p", "a", "x", "1"], ["p", "b", "x", "2"]],
                             columns=checks.KEYS + ["value"])
    actual = reference.copy()
    actual.loc[1, "value"] = bad
    with pytest.raises(ValueError):
        checks.compare(reference, actual, 1e-12)
    with pytest.raises(ValueError, match="Duplicate"):
        checks.compare(reference, reference.iloc[[0, 0]], 1e-12)
    with pytest.raises(ValueError, match="Missing"):
        checks.compare(reference, reference.iloc[:1], 1e-12)
