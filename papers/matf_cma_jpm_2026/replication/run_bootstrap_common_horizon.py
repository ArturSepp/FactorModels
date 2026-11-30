"""Common-horizon conditional frontier precision on the frozen paper inputs.

The primary experiment fixes a common model covariance and mean center,
refits the asset and factor estimators on paired complete quarters, and plots
pointwise bootstrap dispersion. It is conditional on the supplied preprocessing,
factor specification and forward-looking inputs, not a forecasting backtest.

This runner deliberately does not import the legacy mixed-horizon bootstrap.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import cvxpy as cp
import numpy as np
import pandas as pd


ARMS = ("raw", "historical_admitted", "matf", "factor_only")
WIDTH_EPS = 1e-12
SOLVER = os.environ.get("MATF_CMA_SOLVER", "CLARABEL")
SOLVER_OPTIONS = ({"mosek_params": {
    "MSK_IPAR_NUM_THREADS": 1,
    "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": 1e-9,
    "MSK_DPAR_INTPNT_CO_TOL_PFEAS": 1e-9,
    "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-9,
}} if SOLVER == "MOSEK" else {"tol_gap_abs": 1e-9, "tol_feas": 1e-9, "max_iter": 200})


def center_bootstrap(means, fullsample, mu0):
    """Align each empirical input distribution with the common CMA before optimization.

    This conditional precision experiment removes the bootstrap location shift,
    including that induced by reshuffling observations across EWMA age weights.
    It preserves every pairwise draw difference and the input covariance. The
    full-sample estimate is validated for provenance but is not the bootstrap
    distribution's center. Optimized output medians need not equal the baseline.
    """
    means = np.asarray(means, dtype=float)
    fullsample = np.asarray(fullsample, dtype=float)
    mu0 = np.asarray(mu0, dtype=float)
    if means.ndim != 2 or len(means) < 2 or fullsample.shape != means.shape[1:] or mu0.shape != fullsample.shape:
        raise ValueError("mean arrays have incompatible dimensions")
    if not all(np.isfinite(x).all() for x in (means, fullsample, mu0)):
        raise ValueError("non-finite mean input")
    return mu0[None, :] + means - means.mean(axis=0, keepdims=True)


# run_optimisation.solve_max_return_at_vol rebuilds its program per solve;
# this paper-local DPP adapter reuses that exact long-only volatility-cap problem.
class FrontierSolver:
    """A fixed-covariance frontier solver with explicit feasibility validation."""

    def __init__(self, covariance):
        cov = np.asarray(covariance, dtype=float)
        if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or len(cov) < 2:
            raise ValueError("covariance must be a square matrix with at least two assets")
        if not np.isfinite(cov).all() or not np.allclose(cov, cov.T, atol=1e-12, rtol=0):
            raise ValueError("covariance must be finite and symmetric")
        if np.linalg.eigvalsh(cov)[0] <= 0:
            raise ValueError("covariance must be positive definite; no implicit PSD repair")
        self.covariance = cov
        self.lower = np.linalg.cholesky(cov)
        self.weights = cp.Variable(len(cov), nonneg=True)
        self.mu = cp.Parameter(len(cov))
        self.vol = cp.Parameter(nonneg=True)
        self.problem = cp.Problem(
            cp.Maximize(self.mu @ self.weights),
            [cp.sum(self.weights) == 1, cp.norm(self.lower.T @ self.weights) <= self.vol],
        )
        self.last_weights = None
        self.solves = 0
        self.max_risk_excess = 0.0
        self.max_budget_error = 0.0

    def minimum_variance_vol(self):
        w = cp.Variable(len(self.covariance), nonneg=True)
        problem = cp.Problem(cp.Minimize(cp.quad_form(w, self.covariance)),
                             [cp.sum(w) == 1])
        problem.solve(solver=SOLVER, **SOLVER_OPTIONS)
        if problem.status != cp.OPTIMAL or w.value is None:
            raise RuntimeError(f"minimum-variance solve failed: {problem.status}")
        return float(np.sqrt(w.value @ self.covariance @ w.value))

    def frontier(self, mu, vol_targets):
        mu = np.asarray(mu, dtype=float)
        vols = np.asarray(vol_targets, dtype=float)
        if mu.shape != (len(self.covariance),) or not np.isfinite(mu).all():
            raise ValueError("invalid expected-return vector")
        if vols.ndim != 1 or not np.isfinite(vols).all() or (vols <= 0).any():
            raise ValueError("invalid volatility targets")
        self.mu.value = mu
        out = np.empty(len(vols))
        fitted = np.empty((len(vols), len(mu)))
        for j, target in enumerate(vols):
            self.vol.value = target
            self.problem.solve(solver=SOLVER, warm_start=True, **SOLVER_OPTIONS)
            if self.problem.status != cp.OPTIMAL or self.weights.value is None:
                raise RuntimeError(f"frontier solve failed at {target}: {self.problem.status}")
            w = np.asarray(self.weights.value, dtype=float)
            risk = float(np.sqrt(w @ self.covariance @ w))
            budget_error = abs(float(w.sum()) - 1)
            if (w.min() < -1e-7 or budget_error > 1e-7 or risk > target + 2e-7):
                raise RuntimeError(f"frontier solution violates constraints: risk={risk}, cap={target}")
            fitted[j] = w
            out[j] = mu @ w
            self.solves += 1
            self.max_risk_excess = max(self.max_risk_excess, risk - target)
            self.max_budget_error = max(self.max_budget_error, budget_error)
        self.last_weights = fitted
        return out


def summarize_paths(paths, grid):
    """Pointwise dispersion, with no silent omission of non-finite draws."""
    grid = np.asarray(grid, dtype=float)
    result = pd.DataFrame(index=pd.Index(grid, name="volatility_cap"))
    counts = set()
    for name, values in paths.items():
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(grid) or values.shape[0] < 2:
            raise ValueError("invalid frontier path shape")
        if not np.isfinite(values).all():
            raise ValueError("non-finite frontier paths; report failures before computing bands")
        counts.add(len(values))
        quantiles = np.quantile(values, [0.05, 0.50, 0.95], axis=0)
        for suffix, row in zip(("p05", "p50", "p95"), quantiles):
            result[f"{name}_{suffix}"] = row
        result[f"{name}_width"] = quantiles[2] - quantiles[0]
    if len(counts) != 1:
        raise ValueError("frontier methods must have identical paired draw counts")
    if "raw_width" in result and "matf_width" in result:
        denominator = result["matf_width"].where(result["matf_width"] > WIDTH_EPS)
        result["ratio"] = result["raw_width"] / denominator
    return result


def _json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    if isinstance(value, (pd.Series, pd.DataFrame)):
        return value.to_dict()
    raise TypeError(f"cannot encode {type(value)!r}")


def _clean_metadata(value):
    """Encode missing legacy manifest fields as JSON null, never numerical observations."""
    if isinstance(value, dict):
        return {str(k): _clean_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_metadata(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path, data):
    Path(path).write_text(json.dumps(_clean_metadata(data), indent=2, default=_json_default,
                                    allow_nan=False) + "\n", encoding="utf-8")


def _load_inputs():
    from governed_cma_projection import load_paper_inputs
    return load_paper_inputs()


def _runtime_source_provenance():
    """Identify the actually imported scientific sources, including local source exports."""
    import factorlasso
    import qis
    sources = {}
    for module in (factorlasso, qis):
        root = Path(module.__file__).resolve().parent
        files = {path.relative_to(root).as_posix(): sha256(path.read_bytes()).hexdigest()
                 for path in sorted(root.rglob("*.py"))}
        digest = sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
        sources[module.__name__] = {"package_root": str(root), "python_files": len(files),
                                    "python_source_bundle_sha256": digest}
    return sources


_WORKER_ESTIMATOR = None
_WORKER_PANEL = None


def _fit_initializer(equal_weighted=False):
    from bootstrap_common_horizon import build_common_horizon
    from bootstrap_estimators import BootstrapEstimators
    global _WORKER_ESTIMATOR, _WORKER_PANEL
    inputs = _load_inputs()
    _WORKER_PANEL = build_common_horizon(inputs, frequency="QE")
    _WORKER_ESTIMATOR = BootstrapEstimators(inputs, _WORKER_PANEL.assets,
                                           _WORKER_PANEL.factors,
                                           equal_weighted=equal_weighted)


def _gls_cache_payload(result):
    """Persist GLS inputs additively without changing historical fitted arrays."""
    factor_component = result.betas @ result.factor_covar @ result.betas.T
    return {"means": result.means, "betas": result.betas, "alpha": result.alpha,
            "raw_covar": result.raw_covar, "matf_covar": result.matf_covar,
            "factor_covariance": result.factor_covar,
            "residual_variances": np.diag(result.matf_covar-factor_component),
            "admitted_alpha": result.means["matf"]-result.means["factor_only"],
            "solver_success": True}


def _fit_draw(indices):
    result = _WORKER_ESTIMATOR.fit(_WORKER_PANEL.assets.iloc[indices],
                                    _WORKER_PANEL.factors.iloc[indices])
    return _gls_cache_payload(result)


_FRONTIER_SOLVER = None
_FRONTIER_GRID = None


def _frontier_initializer(covariance, grid):
    global _FRONTIER_SOLVER, _FRONTIER_GRID
    _FRONTIER_SOLVER = FrontierSolver(covariance)
    _FRONTIER_GRID = grid


def _frontier_draw(means):
    values = np.stack([_FRONTIER_SOLVER.frontier(mu, _FRONTIER_GRID) for mu in means])
    return values, _FRONTIER_SOLVER.max_risk_excess, _FRONTIER_SOLVER.max_budget_error


def estimate_draws(inputs, panel, estimator, args, output):
    from bootstrap_common_horizon import paired_bootstrap_indices
    indices = paired_bootstrap_indices(panel, num_samples=args.draws,
                                       block_size=args.block, seed=args.seed)
    means = {name: [] for name in estimator.baseline.means}
    stored = {name: [] for name in ("betas", "alpha", "raw_covar", "matf_covar",
                                   "factor_covariance", "residual_variances",
                                   "admitted_alpha", "solver_success")}
    start = time.monotonic()
    if args.workers > 1:
        pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_fit_initializer,
                                   initargs=(args.equal_weighted,))
        iterator = pool.map(_fit_draw, indices.T, chunksize=4)
    else:
        pool = None
        def serial_results():
            for index in indices.T:
                fit = estimator.fit(panel.assets.iloc[index], panel.factors.iloc[index])
                yield _gls_cache_payload(fit)
        iterator = serial_results()
    try:
        for draw, result in enumerate(iterator, start=1):
            for name in means:
                means[name].append(np.asarray(result["means"][name]))
            for name in stored:
                stored[name].append(np.asarray(result[name]))
            if draw % 100 == 0 or draw == args.draws:
                print(f"Refitted draws: {draw}/{args.draws}; elapsed {time.monotonic()-start:.1f}s",
                      flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
    arrays = {f"means_{name}": np.stack(values) for name, values in means.items()}
    arrays.update({name: np.stack(values) for name, values in stored.items()})
    arrays["indices"] = indices
    arrays.update({f"baseline_{name}": np.asarray(value)
                   for name, value in estimator.baseline.means.items()})
    baseline = _gls_cache_payload(estimator.baseline)
    arrays.update({f"baseline_{name}": np.asarray(baseline[name])
                   for name in ("betas", "residual_variances", "factor_covariance",
                                "admitted_alpha")})
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("estimation produced non-finite output")
    arrays["asset_names"] = np.asarray(panel.assets.columns, dtype=str)
    arrays["factor_names"] = np.asarray(panel.factors.columns, dtype=str)
    arrays["gls_cache_schema"] = np.asarray("paired-estimator-gls-v1")
    np.savez_compressed(output / "estimator_draws.npz", **arrays)
    return arrays


def plot_frontier(table, baseline, cash, benchmark, manifest, output):
    """Use the paper's QIS plotting layer and style; add bootstrap shading.

    Panels carry (A)/(B) titles only; the figure title and explanatory notes live in the
    manuscript caption and Notes (layout 2026-09-27).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MultipleLocator
    import qis
    import exhibit_style as es

    fig = plt.figure(figsize=(11.2, 5.2))
    gs = fig.add_gridspec(1, 2, wspace=0.13)
    left = fig.add_subplot(gs[0, 0])
    right = fig.add_subplot(gs[0, 1], sharex=left, sharey=left)
    grid = table.index.to_numpy()
    for ax, arm, title, color in (
        (left, "raw", "(A) Historical means", es.ORANGE),  # titles match manuscript terms
        (right, "matf", "(B) MATF-CMAs", es.BLUE),
    ):
        values = pd.DataFrame({"Bootstrap median": table[f"{arm}_p50"] + cash,
                               "Common Q2 frontier": baseline + cash}, index=grid)
        qis.plot_line(values, colors=[color, "#444444"],
                      linestyles=["-", "--"], linewidth=1.8,
                      legend_loc="upper left", legend_stats=qis.LegendStats.NONE,
                      xlabel="Annual volatility cap", ylabel="Expected total return" if arm == "raw" else "",
                      xvar_format="{:.0%}", yvar_format="{:.0%}", fontsize=10,
                      title=title, ax=ax)
        ax.fill_between(grid, table[f"{arm}_p05"] + cash,
                        table[f"{arm}_p95"] + cash, alpha=0.19, color=color, zorder=1)
        ax.axvline(benchmark, color="#7f7f7f", ls=":", lw=1)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_locator(MultipleLocator(0.02))
        es.style_axis(ax, grid_axis="y", fontsize=10)
    plt.setp(right.get_yticklabels(), visible=False)
    fig.subplots_adjust(top=0.92, bottom=0.12, left=0.09, right=0.98)
    es.apply_public_labels(fig)
    fig.savefig(output / "frontier_precision.pdf", bbox_inches="tight")
    es.save_figure(fig, "frontier_precision.png", local_path=output)
    plt.close(fig)


def run(args):
    from bootstrap_common_horizon import build_common_horizon
    from bootstrap_estimators import BootstrapEstimators
    from run_optimisation import build_moments, get_benchmark
    inputs = _load_inputs()
    panel = build_common_horizon(inputs, frequency="QE")
    if not panel.audit.get("economic_means_verified", False):
        raise ValueError("economic return means require a verified provenance audit before a figure run")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    estimator = BootstrapEstimators(inputs, panel.assets, panel.factors,
                                    equal_weighted=args.equal_weighted)
    covariance, mu0, cash = build_moments(inputs)
    mu0 = mu0.loc[panel.assets.columns].to_numpy()
    covariance = covariance.loc[panel.assets.columns, panel.assets.columns].to_numpy()
    benchmark_weights = get_benchmark(inputs).loc[panel.assets.columns].to_numpy()
    benchmark_vol = float(np.sqrt(benchmark_weights @ covariance @ benchmark_weights))
    solver = FrontierSolver(covariance)
    lower = solver.minimum_variance_vol() * 1.03
    upper = max(0.15, benchmark_vol * 1.25)
    grid = np.unique(np.r_[np.linspace(lower, upper, args.grid_points), benchmark_vol])
    baseline = solver.frontier(mu0, grid)
    manifest = {
        "status": "pilot" if args.mode == "pilot" else "generated_primary_figure",
        "snapshot": inputs.tag, "n_obs": len(panel.assets),
        "sample_start": str(panel.assets.index[0].date()),
        "sample_end": str(panel.assets.index[-1].date()),
        "draws": args.draws, "seed": args.seed, "block_quarters": args.block,
        "workers": args.workers, "frontier_solver": SOLVER, "grid": grid.tolist(), "benchmark_vol": benchmark_vol,
        "cash": cash, "center_mu_excess": mu0.tolist(),
        "covariance_fixed": True, "loadings_refitted": True, "prior_draws": False,
        "centering_method": "empirical_bootstrap_mean",
        "pe_alpha_admission": float(inputs.assets.loc["MP503001 Index", "w_paper"]),
        "panel_audit": panel.audit, "estimator_spec": estimator.spec_dict,
        "source_manifest": inputs.manifest,
        "runtime_source_provenance": _runtime_source_provenance(),
        "versions": {name: version(name) for name in
                     ("numpy", "pandas", "qis", "factorlasso", "cvxpy", "clarabel")},
        "code_sha256": {name: sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                         for name in ("bootstrap_common_horizon.py", "bootstrap_estimators.py",
                                      "run_bootstrap_common_horizon.py")},
        "interpretation": "Pointwise conditional sampling dispersion, not confidence or forecast-error bands.",
        "pending_roadmap_gates": ["independent-seed Monte Carlo stability", "joint covariance experiment",
                                   "full robustness matrix", "known-truth bias/RMSE study",
                                   "manuscript integration"],
    }
    manifest = json.loads(json.dumps(_clean_metadata(manifest), default=_json_default,
                                      allow_nan=False))
    if not 0 <= manifest["pe_alpha_admission"] <= 1:
        raise ValueError("PE admission must be in [0, 1]")
    cache_path = output / "estimator_draws.npz"
    if args.reuse_estimates:
        if not (output / "run_manifest.json").exists():
            raise ValueError("cache requires its original run manifest")
        old = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
        for name in ("draws", "seed", "block_quarters", "n_obs", "estimator_spec",
                     "source_manifest", "versions", "runtime_source_provenance"):
            if old[name] != manifest[name]:
                raise ValueError(f"cache configuration mismatch: {name}")
        for name in ("bootstrap_common_horizon.py", "bootstrap_estimators.py"):
            if old["code_sha256"][name] != manifest["code_sha256"][name]:
                raise ValueError(f"cache estimator source mismatch: {name}")
        if sha256(cache_path.read_bytes()).hexdigest() != old.get("estimator_cache_sha256"):
            raise ValueError("cache content does not match its recorded hash")
        arrays = dict(np.load(cache_path, allow_pickle=False))
    else:
        _write_json(output / "run_manifest.json", manifest)
        arrays = estimate_draws(inputs, panel, estimator, args, output)
    manifest["estimator_cache_sha256"] = sha256(cache_path.read_bytes()).hexdigest()
    if getattr(args, "estimates_only", False):
        manifest["status"] = "estimator_cache_complete"
        manifest["estimates_only"] = True
    _write_json(output / "run_manifest.json", manifest)
    for name in ARMS:
        if arrays[f"means_{name}"].shape != (args.draws, len(mu0)):
            raise ValueError(f"invalid cached mean-array shape: {name}")
        if not np.array_equal(arrays[f"baseline_{name}"], estimator.baseline.means[name]):
            if not np.allclose(arrays[f"baseline_{name}"], estimator.baseline.means[name],
                               rtol=1e-10, atol=1e-12):
                raise ValueError(f"cached baseline does not reproduce: {name}")
    if getattr(args, "estimates_only", False):
        print(f"Verified paired estimator cache: {cache_path}", flush=True)
        return
    paths = {name: np.empty((args.draws, len(grid))) for name in ARMS}
    reference_levels = {name: solver.frontier(np.asarray(estimator.baseline.means[name]), grid)
                        for name in ARMS}
    centered = {name: center_bootstrap(arrays[f"means_{name}"],
                                       np.asarray(estimator.baseline.means[name]), mu0)
                for name in ARMS}
    solve_start = time.monotonic()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_frontier_initializer,
                                 initargs=(covariance, grid)) as pool:
            items = (np.stack([centered[name][b] for name in ARMS]) for b in range(args.draws))
            for b, (values, risk_error, budget_error) in enumerate(
                    pool.map(_frontier_draw, items, chunksize=5)):
                for j, name in enumerate(ARMS):
                    paths[name][b] = values[j]
                solver.solves += len(ARMS) * len(grid)
                solver.max_risk_excess = max(solver.max_risk_excess, risk_error)
                solver.max_budget_error = max(solver.max_budget_error, budget_error)
                if (b + 1) % 100 == 0 or b + 1 == args.draws:
                    print(f"Frontiers: {b+1}/{args.draws}; solve time {time.monotonic()-solve_start:.1f}s",
                          flush=True)
    else:
        for b in range(args.draws):
            for name in ARMS:
                paths[name][b] = solver.frontier(centered[name][b], grid)
            if (b + 1) % 100 == 0 or b + 1 == args.draws:
                print(f"Frontiers: {b+1}/{args.draws}; solve time {time.monotonic()-solve_start:.1f}s",
                      flush=True)
    table = summarize_paths(paths, grid)
    table["common_baseline"] = baseline
    table.to_csv(output / "frontier_bands.csv")
    pd.DataFrame(reference_levels, index=pd.Index(grid, name="volatility_cap")).to_csv(
        output / "uncentered_full_sample_frontiers.csv")
    np.savez_compressed(output / "frontier_paths.npz", grid=grid, baseline=baseline, **paths)
    headline = table.loc[benchmark_vol]
    manifest.update({"headline_ratio": (float(headline["ratio"])
                                         if np.isfinite(headline["ratio"]) else None),
                     "headline_raw_width": float(headline["raw_width"]),
                     "headline_matf_width": float(headline["matf_width"]),
                     "solver_diagnostics": {"solves": solver.solves,
                                             "max_risk_excess": solver.max_risk_excess,
                                             "max_budget_error": solver.max_budget_error,
                                             "failed": 0},
                     "elapsed_seconds": time.monotonic()-start})
    plot_frontier(table, baseline, cash, benchmark_vol, manifest, output)
    for filename in ("estimator_draws.npz", "frontier_paths.npz", "frontier_bands.csv",
                     "uncentered_full_sample_frontiers.csv", "frontier_precision.pdf",
                     "frontier_precision.png"):
        manifest.setdefault("output_sha256", {})[filename] = sha256((output / filename).read_bytes()).hexdigest()
    _write_json(output / "run_manifest.json", manifest)
    print(json.dumps({key: manifest[key] for key in
                       ("headline_ratio", "headline_raw_width", "headline_matf_width", "elapsed_seconds")}),
          flush=True)


def load_frontier_cache(output):
    """Recover a verified numerical figure without requiring old images or source panels."""
    output = Path(output)
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    for filename in ("frontier_paths.npz", "frontier_bands.csv"):
        if sha256((output / filename).read_bytes()).hexdigest() != manifest["output_sha256"][filename]:
            raise ValueError(f"artifact hash mismatch: {filename}")
    with np.load(output / "frontier_paths.npz", allow_pickle=False) as data:
        grid, baseline = data["grid"], data["baseline"]
        if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
                or (np.diff(grid) <= 0).any() or (grid <= 0).any()):
            raise ValueError("cached grid must be finite, positive and strictly increasing")
        if not np.array_equal(grid, np.asarray(manifest["grid"])):
            raise ValueError("manifest and cached grids differ")
        if baseline.shape != grid.shape or not np.isfinite(baseline).all():
            raise ValueError("invalid cached baseline")
        if any(data[name].shape[0] != manifest["draws"] for name in ARMS):
            raise ValueError("manifest draw count differs from cached paths")
        table = summarize_paths({name: data[name] for name in ARMS}, grid)
        table["common_baseline"] = baseline
    written = pd.read_csv(output / "frontier_bands.csv", index_col=0)
    if written.shape != table.shape or list(written.columns) != list(table.columns):
        raise ValueError("cached band table schema differs from frontier paths")
    if not np.allclose(written.index.to_numpy(), grid, rtol=0, atol=1e-14):
        raise ValueError("cached band table uses different volatility caps")
    if not np.allclose(table.to_numpy(), written[table.columns].to_numpy(),
                       rtol=1e-10, atol=1e-12, equal_nan=True):
        raise ValueError("cached frontier paths do not reproduce saved bands or baseline")
    if (not np.isfinite(manifest["cash"]) or not np.isfinite(manifest["benchmark_vol"])
            or np.count_nonzero(np.isclose(grid, manifest["benchmark_vol"], rtol=0, atol=1e-14)) != 1):
        raise ValueError("invalid cash anchor or benchmark cap")
    if not 0 <= manifest["pe_alpha_admission"] <= 1 or manifest["solver_diagnostics"]["failed"]:
        raise ValueError("invalid policy or solver diagnostics")
    return manifest, table


def verify_artifacts(output):
    """Verify every saved output hash and independently reconstruct bands and baseline."""
    output = Path(output)
    manifest, _ = load_frontier_cache(output)
    for filename, digest in manifest["output_sha256"].items():
        if sha256((output / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"artifact hash mismatch: {filename}")
    print("Artifact hashes and independently recomputed bands passed.")


def render_cached_frontier(output):
    """Re-render verified cached results, preserving the numerical generation provenance."""
    output = Path(output)
    manifest, table = load_frontier_cache(output)
    images = ("frontier_precision.pdf", "frontier_precision.png")
    prior_images = {name: manifest["output_sha256"].get(name) for name in images}
    plot_frontier(table, table["common_baseline"].to_numpy(), manifest["cash"],
                  manifest["benchmark_vol"], manifest, output)
    for name in images:
        manifest["output_sha256"][name] = sha256((output / name).read_bytes()).hexdigest()
    receipt = {
        "layout": "two_frontier_panels; width comparison reported in manuscript prose",
        "renderer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "numerical_source_sha256": {name: manifest["output_sha256"][name]
                                    for name in ("frontier_paths.npz", "frontier_bands.csv")},
        "previous_image_sha256": prior_images,
        "image_sha256": {name: manifest["output_sha256"][name] for name in images},
    }
    manifest["figure_render"] = receipt
    _write_json(output / "figure_render_receipt.json", receipt)
    _write_json(output / "run_manifest.json", manifest)
    print("Figure regenerated from verified cached paths; numerical outputs preserved.")


def export_paper_figure(output):
    """Reject export of a superseded frontier to the live manuscript."""
    raise ValueError("Exhibit 9 is produced by run_bootstrap_policy_precision.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "publication", "plot-only", "verify-artifacts"), default="pilot")
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--grid-points", type=int, default=24)
    parser.add_argument("--equal-weighted", action="store_true")
    parser.add_argument("--reuse-estimates", action="store_true")
    parser.add_argument("--estimates-only", action="store_true",
                        help="write validated paired draws for the policy runner without retired frontier solves")
    parser.add_argument("--export-paper-figure", action="store_true",
                        help="retired; Exhibit 9 is produced by run_bootstrap_policy_precision.py")
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[3] /
                         "outputs/frontier_precision/2026q2_common_horizon"))
    args = parser.parse_args()
    if args.draws is None:
        args.draws = 5000 if args.mode == "publication" else 500
    if args.mode == "verify-artifacts":
        verify_artifacts(args.output)
    elif args.mode == "plot-only":
        render_cached_frontier(args.output)
    else:
        if args.draws < 2 or args.workers < 1 or args.block < 1:
            parser.error("draws >= 2, workers >= 1 and block >= 1 are required")
        if args.mode == "publication" and args.draws < 5000:
            parser.error("the primary publication run requires at least 5000 draws")
        run(args)
    if args.export_paper_figure:
        export_paper_figure(args.output)


if __name__ == "__main__":
    main()
