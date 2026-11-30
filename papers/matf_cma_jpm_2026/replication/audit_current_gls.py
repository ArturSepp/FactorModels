"""Verify current paper-sleeve conditional GLS inference without changing inputs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    return value


def write_json(path, obj):
    path.write_text(json.dumps(clean(obj), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replication", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.replication))
    from governed_cma_projection import load_paper_inputs
    from horizon_consensus_2026 import build_consensus_provider
    from local_path import get_snapshot_path
    from run_provider_exhibits import PROVIDERS_FILE, load_provider_vectors, build_provider_excess_vector
    from factormodels.gls_diagnostic import (
        CmaDiagnosticInputs, compute_cma_diagnostics, compute_conditional_gls_intervals,
        compute_cma_identification,
    )

    inputs = load_paper_inputs()
    args.output.mkdir(parents=True, exist_ok=True)
    assets = inputs.assets
    admission = assets.w_paper * assets.alpha
    consensus = build_consensus_provider()
    held_consensus = consensus.index[consensus.source.eq("held_at_matf")].tolist()
    vectors = {"MATF": assets.factor_excess_cma + admission,
               "Consensus": build_provider_excess_vector(
                   inputs, consensus.total_cma_arith, held_consensus)}
    held = {"MATF": [], "Consensus": held_consensus}
    providers_path = get_snapshot_path(inputs.tag) / PROVIDERS_FILE
    if providers_path.exists():
        for provider, block in load_provider_vectors(snapshot=inputs.tag).groupby("provider"):
            block = block.set_index("sleeve")
            held[provider] = block.index[block.source.eq("held_at_matf")].tolist()
            vectors[provider] = build_provider_excess_vector(inputs, block.total_cma_arith, held[provider])
    else:
        # the provider vectors A to D are licensed inputs; without them the audit covers MATF and Consensus
        print(f"{PROVIDERS_FILE} absent from snapshot {inputs.tag!r}: the provider vectors A to D are licensed "
              f"and not distributed; auditing the MATF and Consensus forecasts only")

    checks, summaries, factors, all_ci, all_identification = [], [], [], [], []
    inputs.betas.to_csv(args.output / "betas.csv")
    inputs.factor_covar.to_csv(args.output / "factor_covariance.csv")
    inputs.factor_premia.to_csv(args.output / "calibrated_factor_premia.csv")
    pd.DataFrame(vectors).to_csv(args.output / "provider_excess_forecasts.csv")
    pd.DataFrame({"native_paper_admission": admission,
                  "residual_variance": assets.resid_vol.pow(2),
                  "cash": assets.rf_rate}).to_csv(args.output / "asset_inputs.csv")
    for universe, ids in (("full18", assets.index),
                          ("common17", assets.index.difference(held_consensus, sort=False))):
        for provider, base in vectors.items():
            for alpha_weight in (0., .5, 1.):
                view = f"{universe}_{provider}_credited_alpha_{alpha_weight:g}"
                folder = args.output / view
                folder.mkdir(exist_ok=True)
                target = base.loc[ids] - alpha_weight * admission.loc[ids]
                data = CmaDiagnosticInputs(
                    betas=inputs.betas.loc[ids],
                    residual_variances=assets.loc[ids, "resid_vol"].pow(2),
                    excess_cma=target,
                    factor_covariance=inputs.factor_covar,
                    factor_premia=inputs.factor_premia,
                    asset_metadata=assets.loc[ids].drop(columns=['admitted_alpha'], errors='ignore'),
                    provenance=dict(snapshot=inputs.tag, universe=universe, provider=provider,
                        valuation_date=inputs.manifest.get("valuation_date"),
                        currency="USD", target="published_excess - a * native_paper_admission",
                        credited_alpha_multiplier=alpha_weight,
                        native_paper_admission="w_paper * historical alpha; applied once",
                        source_membership=assets.index.tolist(), report_membership=ids.tolist(),
                        held_at_matf=[x for x in held[provider] if x in ids],
                        source_file_sha256=inputs.manifest.get("file_sha256", {})))
                audit = compute_cma_diagnostics(data)
                ci = compute_conditional_gls_intervals(data)
                identification = compute_cma_identification(data, precision_target=.01)
                if not audit.validation.status.eq("pass").all():
                    raise AssertionError(f"failed canonical diagnostic validation: {view}")
                b = data.betas.to_numpy()
                sd = np.sqrt(data.residual_variances.to_numpy())
                x, z = b / sd[:, None], target.to_numpy() / sd
                beta, _, rank, _ = np.linalg.lstsq(x, z, rcond=None)
                error = z - x @ beta
                sse = float(error @ error)
                df = len(ids) - rank
                np.testing.assert_allclose(beta, audit.factors.implied_premium, atol=2e-10, rtol=2e-9)
                np.testing.assert_allclose(sse, ci.summary["weighted_residual_sse"], atol=1e-12, rtol=2e-9)
                check = dict(view=view, rank=int(rank), residual_df=int(df),
                    maximum_premium_gap=float(np.max(np.abs(beta - audit.factors.implied_premium))),
                    weighted_sse_gap=abs(sse - ci.summary["weighted_residual_sse"]),
                    canonical_validation_rows=len(audit.validation), status="pass")
                if ci.summary["status"] == "conditional_working_model":
                    # Independent reference uses the triangular QR solve rather than FM's SVD.
                    _, r = np.linalg.qr(x, mode="reduced")
                    inv_r = np.linalg.solve(r, np.eye(r.shape[0]))
                    covariance = (sse / df) * inv_r @ inv_r.T
                    se = np.sqrt(np.diag(covariance))
                    critical = t.ppf(.975, df)
                    interval = np.column_stack([beta - critical * se, beta + critical * se])
                    np.testing.assert_allclose(ci.covariance, covariance, atol=2e-11, rtol=2e-8)
                    np.testing.assert_allclose(ci.factors[["lower", "upper"]], interval,
                                               atol=2e-10, rtol=2e-8)
                    fitted = sm.GLS(target.to_numpy(), b, sigma=sd**2).fit(use_t=True)
                    np.testing.assert_allclose(fitted.params, beta, atol=2e-10, rtol=2e-9)
                    np.testing.assert_allclose(fitted.conf_int(alpha=.05), interval,
                                               atol=2e-10, rtol=2e-8)
                    check.update(maximum_interval_gap=float(np.max(np.abs(
                        ci.factors[["lower", "upper"]].to_numpy() - interval))),
                        maximum_statsmodels_interval_gap=float(np.max(np.abs(
                            fitted.conf_int(alpha=.05) - interval))))
                checks.append(check)
                summary = dict(view=view, universe=universe, provider=provider,
                               alpha_weight=alpha_weight, **ci.summary)
                summaries.append(summary)
                for name, frame in asdict(audit).items():
                    if isinstance(frame, pd.DataFrame):
                        frame.to_csv(folder / f"diagnostic_{name}.csv")
                write_json(folder / "diagnostic_summary.json", audit.summary)
                write_json(folder / "provenance.json", data.provenance)
                ci.factors.to_csv(folder / "conditional_gls_intervals.csv")
                ci.covariance.to_csv(folder / "conditional_gls_covariance.csv")
                identification.factors.to_csv(folder / "identification.csv")
                write_json(folder / "conditional_assumptions.json", ci.summary)
                write_json(folder / "identification_assumptions.json", {
                    **identification.summary,
                    "pair_diagnostic": "not applicable: separate G10/EM factors absent from this model"})
                all_ci.append(ci.factors.assign(view=view, universe=universe, provider=provider,
                                               alpha_weight=alpha_weight))
                all_identification.append(identification.factors.assign(
                    view=view, universe=universe, provider=provider, alpha_weight=alpha_weight))
                factors.append(audit.factors.assign(view=view, universe=universe,
                                                   provider=provider, alpha_weight=alpha_weight))
    pd.DataFrame(checks).to_csv(args.output / "independent_validation.csv", index=False)
    pd.concat(all_ci).to_csv(args.output / "conditional_intervals_all_views.csv", index_label="factor")
    pd.concat(all_identification).to_csv(args.output / "identification_all_views.csv", index_label="factor")
    pd.concat(factors).to_csv(args.output / "factor_stability_all_views.csv", index_label="factor")
    write_json(args.output / "summaries.json", summaries)
    write_json(args.output / "manifest.json", dict(
        snapshot=inputs.tag, valuation_date=inputs.manifest.get("valuation_date"), views=len(checks),
        factor_names=inputs.betas.columns.tolist(),
        scope="18 paper sleeves and common17 paper-provider mapping; not full provider universes",
        target_convention="y_a=published arithmetic total minus paper cash minus a*(w_paper*alpha)",
        inputs_fixed=["betas", "residual variances", "cash", "native paper admitted alpha", "factor definitions"],
        conditional_model="y_a=B lambda+epsilon; epsilon~N(0,tau^2D); fixed diagonal D; no intercept",
        scale="tauhat^2=h'D^-1h/(N-rank(B)); D is residual RETURN risk, used only as working forecast-error shape",
        interpretation="95% pointwise conditional working-model intervals, not forecast validation, joint coverage, or prediction bands",
        omitted_uncertainty="loading estimation, residual variance estimation, proxy histories, alpha/cash estimation, correlated forecast errors",
        sensitivity="leave-one-out and 25bp forecast changes retained separately in diagnostic CSVs",
        precision_target=.01, precision_target_units="annual decimal CI half-width",
        held_at_matf=held, validation="canonical accounting plus whitened least squares, QR covariance, Student-t pivot and statsmodels GLS",
        output_hashes={p.relative_to(args.output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in args.output.rglob("*") if p.is_file() and p.name != "manifest.json"}))
    print(json.dumps(dict(output=str(args.output), views=len(checks),
                          all_validation_passed=True, summaries=[{k: s[k] for k in
                          ("view", "rank", "residual_df", "status", "weighted_residual_sse")}
                          for s in summaries]), indent=2))


if __name__ == "__main__":
    main()
