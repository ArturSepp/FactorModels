"""Offline reference workflows execute against the selected installed/source package."""
from pathlib import Path
import json
import runpy
import socket

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = [
    ("native_results.py", 1),
    ("equity_payoff_risk.py", 1),
    ("equity_fx_risk.py", 1), ("minimal_model.py", 1), ("construct_factors.py", 1), ("gls_cma_workflow.py", 1),
    ("reference_workflows.py", 1), ("reference_workflows.py", 2),
    ("methods/factor_covariance_hcgl.py", 1), ("methods/gls_factor_premia.py", 1),
]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Provider access is an error in every offline reference path."""
    def denied(*args, **kwargs):
        raise AssertionError("offline examples must not access the network")
    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket, "create_connection", denied)


@pytest.mark.parametrize("relative,case", EXAMPLES)
def test_offline_reference(relative, case):
    """Every canonical offline example has an actual completion assertion."""
    namespace = runpy.run_path(str(ROOT / "examples" / relative))
    namespace["run_local"](namespace["Locals"](case))


def test_direct_fit_preserves_log_risk_and_arithmetic_report(tmp_path, monkeypatch):
    """Plain input tables feed a direct fit and the declared forecast bridge."""
    import matplotlib.pyplot as plt
    from factormodels.reports.cma_diagnostics import _build_pages
    namespace = runpy.run_path(str(ROOT / "examples" / "reference_workflows.py"))
    result = namespace["inspect_fit"](*namespace["synthetic_prices"]())
    monkeypatch.setenv("FACTORMODELS_OUTPUT_PATH", str(tmp_path / "configured"))
    output = namespace["persist_example"](result, "report")
    assert output == tmp_path / "configured/report"
    assert result["audit"] is not None
    pdf = output / "cma_report.pdf"
    assert pdf.read_bytes().startswith(b"%PDF-") and pdf.stat().st_size > 1000
    assert (output / "asset_covariance.csv").stat().st_size > 100
    for name in ("loadings.csv", "factor_covariance.csv", "residual_covariance.csv", "result_metadata.json"):
        assert (output / name).stat().st_size > 0
    exported = pd.read_csv(output / "asset_covariance.csv", index_col=0)
    pd.testing.assert_frame_equal(exported, result["snapshot"].asset_covariance, atol=1e-15, rtol=1e-12)
    metadata = json.loads((output / "result_metadata.json").read_text(encoding="utf-8"))
    assert metadata["covariance_units"] == "annual_asset_log_returns_squared"
    assert metadata["report_status"] == result["report_status"]
    for name in ("forecasts.csv", "factor_assumptions.csv", "construction_channels.csv",
                 "assets.csv", "factors.csv", "validation.csv", "gls_alpha_1_factors.csv"):
        assert (output / name).stat().st_size > 0
    audit_metadata = json.loads((output / "audit_metadata.json").read_text(encoding="utf-8"))
    assert audit_metadata["provenance"]["risk_basis"] == "annualized_log_return_covariance"
    assert audit_metadata["provenance"]["return_units"] == "annual_arithmetic_excess_decimal"
    assert audit_metadata["summary"]["accounting_status"] == "pass"
    pages = _build_pages(result["audit"], pages=2)
    try:
        for page in pages:
            text = "\n".join(item.get_text() for item in page.texts)
            assert "Annual log-risk approximation" in text
            assert "Annual arithmetic excess returns" in text
            assert "4 assets / 2 factors" in text
    finally:
        for page in pages:
            plt.close(page)
    forecasts = pd.read_csv(output / "forecasts.csv", index_col=0)
    np.testing.assert_allclose(forecasts.gls_target,
                               forecasts.provider_total-forecasts.cash-forecasts.credited_alpha)
    np.testing.assert_allclose(forecasts.audit_excess_target, forecasts.provider_total-forecasts.cash)
    np.testing.assert_allclose(result["audit"].assets.admitted_alpha, forecasts.credited_alpha)
    with pytest.raises(FileExistsError):
        namespace["persist_example"](result, output)


def test_arithmetic_gls_cma_report_preserves_forecast_channels_and_real_pdf(tmp_path, monkeypatch):
    """A separate arithmetic calibration supplies real table/PDF report coverage."""
    namespace = runpy.run_path(str(ROOT / "examples" / "gls_cma_workflow.py"))
    result = namespace["arithmetic_example"]()
    monkeypatch.setenv("FACTORMODELS_OUTPUT_PATH", str(tmp_path / "configured"))
    output = namespace["persist_example"](result, "arithmetic")
    assert output == tmp_path / "configured/arithmetic"
    pdf = output / "cma_report.pdf"
    assert pdf.read_bytes().startswith(b"%PDF-") and pdf.stat().st_size > 1000
    for name in ("assets.csv", "factors.csv", "validation.csv", "audit_metadata.json",
                 "forecasts.csv", "asset_covariance.csv", "construction_channels.csv",
                 "gls_alpha_1_factors.csv", "gls_alpha_1_covariance.csv"):
        assert (output / name).stat().st_size > 0
    forecasts = pd.read_csv(output / "forecasts.csv", index_col=0)
    np.testing.assert_allclose(forecasts.gls_target,
                               forecasts.provider_total-forecasts.cash-forecasts.credited_alpha)
    np.testing.assert_allclose(forecasts.audit_excess_target, forecasts.provider_total-forecasts.cash)
    np.testing.assert_allclose(result["audit"].assets.excess_cma, forecasts.audit_excess_target)
    np.testing.assert_allclose(result["audit"].assets.admitted_alpha, forecasts.credited_alpha)
    np.testing.assert_allclose(result["audit"].factors.calibrated_premium, result["views"][1.].premia)
    np.testing.assert_allclose(result["audit"].factors.implied_premium, result["views"][0.].premia)
    metadata = json.loads((output / "audit_metadata.json").read_text(encoding="utf-8"))
    assert metadata["provenance"]["return_units"] == "annual_arithmetic_excess_decimal"
    assert metadata["provenance"]["historical_return_basis"] == "monthly_simple_excess_decimal"
    assert metadata["provenance"]["cash_rate"] == .03
    assert metadata["summary"]["accounting_status"] == "pass"
    with pytest.raises(FileExistsError):
        namespace["persist_example"](result, output)


def test_arithmetic_cli_does_not_persist_without_output(monkeypatch, capsys):
    """Computing the arithmetic demonstration alone does not render or write files."""
    namespace = runpy.run_path(str(ROOT / "examples" / "gls_cma_workflow.py"))
    def forbidden(*args, **kwargs):
        raise AssertionError("arithmetic example persisted without an explicit output")
    run_cli = namespace["run_cli"]
    monkeypatch.setitem(run_cli.__globals__, "persist_example", forbidden)
    monkeypatch.setattr("sys.argv", ["gls_cma_workflow.py"])
    run_cli()
    assert "calibrated_premium" in capsys.readouterr().out


def test_reference_cli_defaults_to_load_only(monkeypatch, capsys):
    """No option triggers a hidden fit, acquisition or persistence."""
    namespace = runpy.run_path(str(ROOT / "examples" / "reference_workflows.py"))
    def forbidden(*args, **kwargs):
        raise AssertionError("load-only entry point attempted another action")
    run_cli = namespace["run_cli"]
    for name in ("inspect_fit", "persist_example", "acquire_proxy_prices"):
        monkeypatch.setitem(run_cli.__globals__, name, forbidden)
    monkeypatch.setattr("sys.argv", ["reference_workflows.py"])
    run_cli()
    assert "Loaded 121 factor observations" in capsys.readouterr().out


def test_reference_cli_fit_does_not_persist_without_output(monkeypatch, capsys):
    """An in-memory fit and connected audit never create unrequested report files."""
    namespace = runpy.run_path(str(ROOT / "examples" / "reference_workflows.py"))
    def forbidden(*args, **kwargs):
        raise AssertionError("reference example persisted without explicit output")
    run_cli = namespace["run_cli"]
    monkeypatch.setitem(run_cli.__globals__, "persist_example", forbidden)
    monkeypatch.setattr("sys.argv", ["reference_workflows.py", "--fit"])
    run_cli()
    assert "available: arithmetic forecast approximation" in capsys.readouterr().out


def test_reference_csv_cli_uses_yaml_and_direct_log_estimation(tmp_path, monkeypatch):
    """Two supplied CSVs become the declared log-return panels without a serializer."""
    from factormodels import FactorCovarEstimator, get_paths
    namespace = runpy.run_path(str(ROOT / "examples" / "reference_workflows.py"))
    factors, prices = namespace["synthetic_prices"]()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    factors.to_csv(inputs / "factors.csv")
    prices.to_csv(inputs / "assets.csv")
    settings = tmp_path / "paths.yaml"
    settings.write_text("RESOURCE_PATH: inputs\nOUTPUT_PATH: outputs\n", encoding="utf-8")
    monkeypatch.setenv("FACTORMODELS_SETTINGS_PATH", str(settings))
    monkeypatch.delenv("FACTORMODELS_RESOURCE_PATH", raising=False)
    get_paths.cache_clear()
    original = FactorCovarEstimator.fit_current
    calls = []

    def record(self, **kwargs):
        """Run the real estimator while capturing the prepared inputs and result."""
        result = original(self, **kwargs)
        calls.append((kwargs, result))
        return result

    monkeypatch.setattr(FactorCovarEstimator, "fit_current", record)
    monkeypatch.setattr("sys.argv", ["reference_workflows.py", "--factor-prices", "factors.csv",
                                     "--asset-prices", "assets.csv", "--fit"])
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    try:
        namespace["run_cli"]()
    finally:
        get_paths.cache_clear()
    assert len(calls) == 1
    supplied, snapshot = calls[0]
    assert supplied["cutoff"] == factors.index[-1]
    assert supplied["assets"] == list(prices.columns)
    pd.testing.assert_frame_equal(supplied["risk_factor_prices"], factors, check_freq=False)
    # Independent log-ratio reference detects a silent switch to arithmetic returns.
    expected = np.log(prices / prices.shift(1)).replace(0., np.nan)
    pd.testing.assert_frame_equal(supplied["asset_returns_dict"]["ME"], expected,
                                  rtol=1e-11, atol=1e-12, check_freq=False)
    assert supplied["asset_returns_dict"]["ME"].iloc[0].isna().all()
    assert snapshot.asset_covariance.shape == (4, 4)
    assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize("arguments", [
    ["--factor-prices", "factors.csv"],
    ["--asset-prices", "assets.csv"],
    ["--factor-prices", "factors.csv", "--asset-prices", "assets.csv", "--acquire-proxy"],
    ["--output", "unrequested"],
])
def test_reference_cli_rejects_incomplete_or_conflicting_inputs(arguments, monkeypatch):
    """Invalid input choices fail before any loading, acquisition or estimation."""
    namespace = runpy.run_path(str(ROOT / "examples" / "reference_workflows.py"))

    def forbidden(*args, **kwargs):
        """Reject side effects before argument validation."""
        raise AssertionError("invalid arguments must fail before actions")

    run_cli = namespace["run_cli"]
    for name in ("inspect_fit", "synthetic_prices", "acquire_proxy_prices", "persist_example"):
        monkeypatch.setitem(run_cli.__globals__, name, forbidden)
    monkeypatch.setattr(pd, "read_csv", forbidden)
    monkeypatch.setattr("sys.argv", ["reference_workflows.py", *arguments])
    with pytest.raises(SystemExit) as error:
        run_cli()
    assert error.value.code == 2


@pytest.mark.parametrize("relative,case", EXAMPLES)
def test_example_case_rejects_unknown_selection(relative, case):
    """Unknown workflows fail before fitting or provider access; integer selection remains defined."""
    namespace = runpy.run_path(str(ROOT / "examples" / relative))
    assert namespace["Locals"](case).value == case
    with pytest.raises(ValueError):
        namespace["run_local"](999)
