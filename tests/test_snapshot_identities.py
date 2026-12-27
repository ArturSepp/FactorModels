"""Covariance identities and fit evidence for snapshots built from annual moments."""

import numpy as np
import pandas as pd
import pytest

import factormodels as fm


def moments():
    """Use the seeded panel of the constructor probe."""
    assets = [f"A{i}" for i in range(4)]
    factors = ["F0", "F1"]
    betas = pd.DataFrame(np.random.default_rng(1).normal(size=(4, 2)), index=assets, columns=factors)
    covariance = pd.DataFrame(np.diag([0.02, 0.01]), index=factors, columns=factors)
    variances = pd.Series([0.01, 0.02, 0.01, 0.03], index=assets)
    return betas, covariance, variances


DATE = pd.Timestamp("2024-12-31")


def check_identities(snapshot):
    """Reconstruct each expected side independently from the public tables."""
    b = snapshot.loadings.to_numpy()
    common = np.einsum("ik,kl,jl->ij", b, snapshot.factor_covariance.to_numpy(), b)
    r = snapshot.residual_covariance.to_numpy()
    v = snapshot.fit_statistics["residual_var"].to_numpy()
    for actual, expected in (
        (snapshot.asset_covariance.to_numpy(), common + r),
        (snapshot.raw_diagonal_reference_covariance.to_numpy(), common + np.diag(v)),
        (np.diag(r), snapshot.residual_var_weight * v),
    ):
        assert np.max(np.abs(actual - expected)) <= 1e-6 * np.max(np.abs(expected)) + 1e-12


@pytest.mark.parametrize("field,identity", [
    ("asset_covariance", "asset_covariance"),
    ("fit_statistics", "raw_diagonal_reference_covariance"),
    ("raw_diagonal_reference_covariance", "raw_diagonal_reference_covariance"),
    ("residual_var_weight", "diag\\(R\\)"),
])
def test_inconsistent_snapshot_is_rejected(field, identity):
    snapshot = fm.snapshot_from_moments(*moments(), date=DATE)
    check_identities(snapshot)
    state = fm.model_to_payload(snapshot)["state"]
    if field == "fit_statistics":
        state[field]["residual_var"] *= 5
    else:
        state[field] = 2 * state[field]
    with pytest.raises(ValueError, match=identity + ".*largest absolute gap"):
        fm.FactorModelSnapshot(**state)


def test_single_precision_round_trip_and_global_tolerance():
    snapshot = fm.snapshot_from_moments(*moments(), date=DATE, residual_var_weight=0.5)
    state = fm.model_to_payload(snapshot)["state"]
    for field in ("loadings", "factor_covariance", "asset_covariance", "residual_covariance",
                  "raw_diagonal_reference_covariance", "fit_statistics"):
        state[field] = state[field].astype("float32").astype(float)
    check_identities(fm.FactorModelSnapshot(**state))

    covariance = snapshot.asset_covariance
    limit = 1e-6 * np.abs(covariance.to_numpy()).max() + 1e-12
    state = fm.model_to_payload(snapshot)["state"]
    for fraction in (0.99, 1.01):
        perturbed = covariance.copy()
        perturbed.iloc[0, 0] += fraction * limit
        state["asset_covariance"] = perturbed
        if fraction < 1:
            check_identities(fm.FactorModelSnapshot(**state))
        else:
            with pytest.raises(ValueError, match="asset_covariance"):
                fm.FactorModelSnapshot(**state)


def test_supplied_fit_evidence_and_derived_views():
    b, f, v = moments()
    table = pd.DataFrame({"residual_var": v, "r2": 0.75, "insample_alpha": 0.002})
    groups = pd.Series(["ME:1", "ME:1", "ME:2", "ME:2"], index=b.index)
    tree = pd.DataFrame(
        [[0, 1, 0.1, 2], [2, 3, 0.2, 2], [4, 5, 0.9, 4]],
        columns=["left", "right", "distance", "n_samples"], index=[f"ME:step_{i}" for i in range(3)],
    )
    cuts = pd.Series({"ME": 0.5})
    history = pd.DataFrame([[0.01, -0.02, 0.03, -0.04]], index=[DATE], columns=b.index)
    snapshot = fm.snapshot_from_moments(
        b, f, v, date=DATE, fit_statistics=table, clusters=groups, linkages=tree, cutoffs=cuts, residuals=history,
    )
    check_identities(snapshot)
    pd.testing.assert_frame_equal(snapshot.fit_statistics, table.assign(cluster=groups))
    pd.testing.assert_series_equal(snapshot.clusters, groups)
    pd.testing.assert_frame_equal(snapshot.linkages, tree)
    pd.testing.assert_series_equal(snapshot.cutoffs, cuts)
    pd.testing.assert_frame_equal(snapshot.residuals, history)
    assert snapshot.fit_diagnostics is not None
    assert snapshot.clusters_by_frequency["ME"].tolist() == ["1", "1", "2", "2"]
    np.testing.assert_array_equal(snapshot.linkages_by_frequency["ME"], tree.to_numpy())
    assert snapshot.cutoffs_by_frequency == {"ME": 0.5}
    assert "cluster" not in table


@pytest.mark.parametrize("defect", ["value", "missing", "order", "labels"])
def test_fit_statistics_must_agree_with_raw_variances(defect):
    b, f, v = moments()
    table = v.rename("residual_var").to_frame()
    if defect == "value":
        table = 5 * table
    elif defect == "missing":
        table = table.rename(columns={"residual_var": "other"})
    elif defect == "order":
        table = table.iloc[::-1]
    else:
        v = v.rename(index={"A0": "wrong"})
    with pytest.raises(ValueError, match="fit_statistics"):
        fm.snapshot_from_moments(b, f, v, date=DATE, fit_statistics=table)
