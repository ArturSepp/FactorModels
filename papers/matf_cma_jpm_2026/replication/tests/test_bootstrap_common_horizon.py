"""Independent horizon, moment and pairing invariants; no snapshot mutations."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from matf.bootstrap_common_horizon import (
    annualized_log_moments, build_common_horizon as assemble_panel, paired_bootstrap_indices,
)


def build_common_horizon(inputs, frequency="QE"):
    """Supply hash-keyed records only for optional archived panels predating self-contained audits."""
    records = {}
    if getattr(inputs, "tag", "").startswith("2026q2"):
        path = Path(__file__).resolve().parents[1] / "bootstrap_panel_audits.json"
        if path.exists():
            records = {(e["panel_sha256"], e["value_sha256"]): e["record"]
                       for e in json.loads(path.read_text(encoding="utf-8"))}
    return assemble_panel(inputs, frequency, archived_audits=records)


def _synthetic(months=120, seed=730):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-31", periods=months, freq="ME")
    innovations = rng.normal(0.006, 0.025, (months, 2))
    nav_dates = pd.DatetimeIndex([pd.Timestamp("1999-12-31"), *dates])
    navs = pd.DataFrame(
        np.vstack([np.ones(2), np.exp(np.cumsum(innovations, axis=0))]) * 100,
        index=nav_dates, columns=["Factor", "Other factor"],
    )
    quarterly = pd.Series(innovations[:, 0], index=dates).resample("QE").sum()
    returns = pd.DataFrame({"Monthly": innovations[:, 0], "Quarterly": quarterly.reindex(dates)}, index=dates)
    meta = pd.DataFrame({"frequency": ["ME", "QE"]}, index=returns.columns)
    inputs = SimpleNamespace(
        assets=meta, factor_covar=pd.DataFrame(np.eye(2), columns=navs.columns, index=navs.columns),
        manifest={}, tag="synthetic",
    )
    inputs.require_panel = {"asset_excess_logreturns": returns, "factor_navs": navs}.__getitem__
    return inputs, returns, navs


def test_duplicate_monthly_and_quarterly_processes_match_exactly():
    inputs, _, _ = _synthetic()
    panel = build_common_horizon(inputs)
    np.testing.assert_allclose(panel.assets.Monthly, panel.assets.Quarterly, atol=1e-15, rtol=0)
    assert panel.assets.corr().iloc[0, 1] == pytest.approx(1.0, abs=1e-14)
    assert panel.annualization_factor == 4
    assert len(panel.assets) == 40


def test_quarter_sums_match_independent_nav_endpoint_differences():
    inputs, returns, navs = _synthetic()
    panel = build_common_horizon(inputs)
    endpoint = navs.loc[navs.index.is_quarter_end, "Factor"]
    direct = np.log(endpoint.to_numpy()[1:] / endpoint.to_numpy()[:-1])
    np.testing.assert_allclose(panel.assets.Monthly, direct, atol=2e-15, rtol=0)
    np.testing.assert_allclose(panel.factors.Factor, direct, atol=2e-15, rtol=0)
    assert returns.Quarterly.loc[~returns.index.is_quarter_end].isna().all()


def test_incomplete_boundary_quarters_are_excluded_and_counted():
    inputs, returns, _ = _synthetic()
    returns.loc[returns.index[0], "Monthly"] = np.nan
    returns.loc[returns.index[-2], "Monthly"] = np.nan
    panel = build_common_horizon(inputs)
    assert len(panel.assets) == 38
    assert [x["date"] for x in panel.audit["excluded_periods"]] == ["2000-03-31", "2009-12-31"]
    assert all(x["observed_asset_period_counts"]["Monthly"] == 2 for x in panel.audit["excluded_periods"])


def test_internal_missing_quarter_is_rejected_not_compressed():
    inputs, returns, _ = _synthetic()
    returns.loc[returns.index[7], "Monthly"] = np.nan
    with pytest.raises(ValueError, match="internal missing"):
        build_common_horizon(inputs)


def test_missing_factor_endpoint_is_not_forward_filled_or_skipped():
    inputs, _, navs = _synthetic()
    navs.loc[pd.Timestamp("2000-06-30"), "Factor"] = np.nan
    with pytest.raises(ValueError, match="internal missing"):
        build_common_horizon(inputs)


def test_quarterly_asset_rejects_synthetic_monthly_observations():
    inputs, returns, _ = _synthetic()
    returns.loc[returns.index[0], "Quarterly"] = 0.001
    with pytest.raises(ValueError, match="non-quarter"):
        build_common_horizon(inputs)


def test_monthly_design_excludes_native_quarterly_assets():
    inputs, _, _ = _synthetic()
    panel = build_common_horizon(inputs, frequency="ME")
    assert panel.assets.columns.tolist() == ["Monthly"]
    assert panel.audit["excluded_assets"] == ["Quarterly"]
    assert len(panel.assets) == 120
    assert panel.annualization_factor == 12


@pytest.mark.parametrize("frequency", ["D", "Q", "annual"])
def test_unknown_frequency_rejected(frequency):
    inputs, _, _ = _synthetic()
    with pytest.raises(ValueError, match="frequency"):
        build_common_horizon(inputs, frequency)


@pytest.mark.parametrize("weighted", [False, True])
def test_moments_match_independent_pair_difference_covariance(weighted):
    values = np.array([[0.08, -0.02], [0.02, 0.01], [-0.05, 0.04], [0.10, 0.12]])
    weights = np.array([1., 2., 3., 5.]) if weighted else np.ones(4)
    normalized = weights / weights.sum()
    mu, cov = annualized_log_moments(pd.DataFrame(values, columns=["A", "B"]), 4,
                                     weights=weights if weighted else None)
    # Pair differences give covariance without subtracting a fitted mean.
    reference = np.zeros((2, 2))
    for i in range(4):
        for j in range(i):
            delta = values[i] - values[j]
            reference += normalized[i] * normalized[j] * np.outer(delta, delta)
    reference *= 4. / (1. - normalized @ normalized)
    np.testing.assert_allclose(cov, reference, atol=2e-17, rtol=0)
    expected = 4. * (normalized @ values) + 0.5 * reference.diagonal()
    np.testing.assert_allclose(mu, expected, atol=5e-17, rtol=0)


def test_jensen_bridge_requires_asset_loading_and_cross_covariance_terms():
    rng = np.random.default_rng(946)
    factor = rng.normal([0.02, 0.005], [0.08, 0.025], (90, 2))
    beta = np.array([[1.5, -0.3], [-0.6, 2.]])
    residual = 0.25 * factor[:, :1] + rng.normal([0.005, -0.001], 0.025, (90, 2))
    asset = factor @ beta.T + residual
    mu_asset, cov_asset = annualized_log_moments(pd.DataFrame(asset), 4)
    mu_factor, cov_factor = annualized_log_moments(pd.DataFrame(factor), 4)
    residual_log_mean = 4. * residual.mean(axis=0)
    arithmetic_alpha = residual_log_mean + 0.5 * (
        cov_asset.to_numpy().diagonal() - beta @ cov_factor.to_numpy().diagonal())
    np.testing.assert_allclose(beta @ mu_factor + arithmetic_alpha, mu_asset, atol=6e-17, rtol=0)
    mu_residual, _ = annualized_log_moments(pd.DataFrame(residual), 4)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(beta @ mu_factor + mu_residual, mu_asset, atol=1e-12, rtol=0)
    # Independent variance identity includes factor/residual cross covariance.
    centered_factor = factor - factor.mean(axis=0)
    centered_residual = residual - residual.mean(axis=0)
    cross = centered_factor.T @ centered_residual / (len(factor) - 1)
    expected_var = np.diag(beta @ np.cov(factor, rowvar=False) @ beta.T).copy()
    expected_var += np.var(residual, axis=0, ddof=1)
    expected_var += 2. * np.sum(beta * cross.T, axis=1)
    np.testing.assert_allclose(expected_var, np.var(asset, axis=0, ddof=1), atol=1e-17, rtol=0)


def test_serial_dependence_does_not_make_four_times_quarter_variance_annual_holding_risk():
    rng = np.random.default_rng(8302)
    innovations = rng.normal(0.003, 0.015, 20000)
    quarter = np.empty_like(innovations)
    quarter[0] = innovations[0]
    for t in range(1, len(quarter)):
        quarter[t] = 0.65 * quarter[t - 1] + innovations[t]
    _, cov = annualized_log_moments(pd.DataFrame({"asset": quarter}), 4)
    assert cov.iloc[0, 0] == pytest.approx(4 * np.var(quarter, ddof=1), rel=1e-14)
    annual_log_variance = np.var(quarter.reshape(-1, 4).sum(axis=1), ddof=1)
    assert annual_log_variance > 2.0 * cov.iloc[0, 0]


def test_moments_reject_missing_values_instead_of_zero_covariance():
    with pytest.raises(ValueError, match="complete finite"):
        annualized_log_moments(pd.DataFrame({"asset": [0.01, np.nan, 0.02]}), 4)


def test_stationary_indices_are_paired_reproducible_and_wrap_circularly():
    inputs, _, _ = _synthetic(months=1200)
    panel = build_common_horizon(inputs)
    first = paired_bootstrap_indices(panel, 8, block_size=4, seed=42)
    second = paired_bootstrap_indices(panel, 8, block_size=4, seed=42)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (400, 8)
    assert first.min() >= 0 and first.max() < 400
    assert ((first[:-1] == 399) & (first[1:] == 0)).any()
    np.testing.assert_allclose(panel.assets.to_numpy()[first, 0], panel.factors.to_numpy()[first, 0],
                               atol=3e-15, rtol=0)


def _local_snapshot_inputs(tag="2026q2_custom"):
    package = Path(__file__).resolve().parents[3] / "cma_data"
    archive = Path(os.environ.get("MATF_TEST_SNAPSHOTS", package / "snapshots"))
    snapshot_path = archive / tag
    if not (snapshot_path / "asset_excess_logreturns.csv").is_file():
        pytest.skip("optional licensed frozen return panels are absent")
    name = "frontier_test_cma_data"
    spec = importlib.util.spec_from_file_location(name, package / "__init__.py",
                                                 submodule_search_locations=[str(package)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.load_snapshot(tag, snapshots_path=snapshot_path.parent), snapshot_path


def test_frozen_local_panels_counts_dates_provenance_and_hashes_unchanged():
    inputs, path = _local_snapshot_inputs()
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.glob("*.csv")}
    q = build_common_horizon(inputs)
    m = build_common_horizon(inputs, "ME")
    assert (q.assets.shape, q.factors.shape) == ((73, 18), (73, 11))
    assert (q.audit["start"], q.audit["end"]) == ("2008-03-31", "2026-03-31")
    assert (m.assets.shape, m.factors.shape) == ((223, 14), (223, 11))
    assert (m.audit["start"], m.audit["end"]) == ("2007-11-30", "2026-05-31")
    assert q.audit["economic_means_verified"]
    assert q.audit["economic_means_provenance"]["economic_means_retained"]
    assert q.assets.mean().abs().max() > 0.005  # levels have not been centered away
    json.dumps(q.audit, allow_nan=False)
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.glob("*.csv")}


@pytest.mark.parametrize("tag", ["2026q2_custom", "2026q2_custom_ig_hy",
                                 "2026q2_custom_ig_hy_ig_prior"])
def test_mean_retention_audit_does_not_certify_modified_memory_from_manifest_alone(tag):
    inputs, _ = _local_snapshot_inputs(tag)
    changed = inputs.require_panel("asset_excess_logreturns").copy()
    changed -= changed.mean()
    substitute = SimpleNamespace(
        assets=inputs.assets, factor_covar=inputs.factor_covar,
        manifest=inputs.manifest, tag=inputs.tag,
    )
    substitute.require_panel = {
        "asset_excess_logreturns": changed,
        "factor_navs": inputs.require_panel("factor_navs"),
    }.__getitem__
    panel = build_common_horizon(substitute)
    assert panel.audit["economic_means_verified"] is False
    assert panel.audit["economic_means_provenance"] is None


def test_split_credit_snapshot_has_independently_audited_economic_panel():
    """The revised panel is audited against its own source and keeps all twelve factors."""
    inputs, _ = _local_snapshot_inputs("2026q2_custom_ig_hy")
    panel = build_common_horizon(inputs)
    assert (panel.assets.shape, panel.factors.shape) == ((73, 18), (73, 12))
    assert panel.factors.columns.tolist() == [
        "Equity", "Rates", "Credit IG US", "Credit HY US", "Credit EM",
        "Carry G10", "Carry EM", "Inflation", "Commodities", "Private Equity",
        "Rates Vol", "Fx"]
    assert (panel.audit["start"], panel.audit["end"]) == ("2008-03-31", "2026-03-31")
    assert panel.audit["economic_means_verified"]
    provenance = panel.audit["economic_means_provenance"]
    assert provenance["date"] == "2026-09-23"
    assert provenance["workbook_sha256_at_audit"] == inputs.manifest["source_workbook_sha256"]
    assert provenance["workbook_panel_missing_masks_equal"]
    assert provenance["excess_panel_workbook_max_abs_difference"] < 1e-16
    assert not panel.factors["Credit IG US"].equals(panel.factors["Credit HY US"])


def test_dm_ig_prior_snapshot_changes_policy_without_changing_bootstrap_observations():
    """The IG-prior revision uses identical audited returns and an explicit instrument flag."""
    inputs, _ = _local_snapshot_inputs("2026q2_custom_ig_hy_ig_prior")
    previous, _ = _local_snapshot_inputs("2026q2_custom_ig_hy")
    for name in ("asset_excess_logreturns", "asset_total_returns", "factor_navs"):
        pd.testing.assert_frame_equal(inputs.require_panel(name), previous.require_panel(name))
        assert inputs.manifest["file_sha256"][f"{name}.csv"] == previous.manifest["file_sha256"][f"{name}.csv"]
    panel = build_common_horizon(inputs)
    assert (panel.assets.shape, panel.factors.shape) == ((73, 18), (73, 12))
    assert panel.audit["economic_means_verified"]
    assert inputs.assets.index[inputs.assets["dm_ig_prior_eligible"].eq(True)].tolist() == [
        "LGCPTRUH Index"]
    config = {row["Unnamed: 0"]: row["value"] for row in inputs.manifest["prod_config_snapshot"]}
    old_config = {row["Unnamed: 0"]: row["value"] for row in previous.manifest["prod_config_snapshot"]}
    assert float(config["beta_prior_policy.dm_ig_beta_prior"]) == 1.0
    assert float(config["beta_prior_policy.dm_ig_prior_other_factors"]) == 0.0
    assert "beta_prior_policy.dm_ig_beta_prior" not in old_config
