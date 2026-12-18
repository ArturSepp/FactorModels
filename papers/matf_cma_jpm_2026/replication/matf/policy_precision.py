"""Paired bootstrap of the eight investable policies in Exhibit 9."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import time

import cvxpy as cp
import numpy as np
import pandas as pd

from .bootstrap_common_horizon import build_common_horizon
from .bootstrap_estimators import BootstrapEstimators, estimate_draws
from .policy import BAND, TE_CONSTRAINT, build_moments, get_benchmark, solve_mandate

OPTIONS = {
    "MOSEK": {"mosek_params": {"MSK_IPAR_NUM_THREADS": 1, "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": 1e-9,
                               "MSK_DPAR_INTPNT_CO_TOL_PFEAS": 1e-9, "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-9}},
    "CLARABEL": {"tol_gap_abs": 1e-9, "tol_feas": 1e-9, "max_iter": 200},
}
_WORKER_SOLVER = None
ARMS = ("raw", "historical_admitted", "matf", "factor_only")
WIDTH_EPS = 1e-12
MANDATES = ("Income w/o Alts", "Low w/o Alts", "Balanced w/o Alts", "Growth w/o Alts",
            "Income with Alts", "Low with Alts", "Balanced with Alts", "Growth with Alts")


@dataclass(frozen=True)
class Draws:
    """The publication experiment uses the same number and length of draws for each seed."""

    seed: int
    workers: int
    draws: int = 20_000
    block: int = 4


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


def summarize_paths(paths, grid):
    """Pointwise dispersion, with no silent omission of non-finite draws."""
    grid = np.asarray(grid, dtype=float)
    result = pd.DataFrame(index=pd.Index(grid, name="mandate"))
    counts = set()
    for name, values in paths.items():
        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != len(grid) or values.shape[0] < 2:
            raise ValueError("invalid policy path shape")
        if not np.isfinite(values).all():
            raise ValueError("non-finite policy paths; report failures before computing bands")
        counts.add(len(values))
        quantiles = np.quantile(values, [0.05, 0.50, 0.95], axis=0)
        for suffix, row in zip(("p05", "p50", "p95"), quantiles):
            result[f"{name}_{suffix}"] = row
        result[f"{name}_width"] = quantiles[2] - quantiles[0]
    if len(counts) != 1:
        raise ValueError("policy methods must have identical paired draw counts")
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


class PolicySolver:
    """Reuse one DPP program per benchmark under the published SAA constraints."""

    def __init__(self, covariance: np.ndarray, benchmarks: np.ndarray, solver="CLARABEL"):
        """Build one fixed-covariance problem for each benchmark."""
        self.solver = solver
        cov = np.asarray(covariance, dtype=float)
        bm = np.asarray(benchmarks, dtype=float)
        if (cov.ndim != 2 or cov.shape[0] != cov.shape[1] or bm.shape[1:] != (cov.shape[0],)
                or not np.isfinite(cov).all() or not np.isfinite(bm).all()
                or not np.allclose(cov, cov.T, rtol=0, atol=1e-12)
                or np.linalg.eigvalsh(cov)[0] <= 0
                or (bm < 0).any() or not np.allclose(bm.sum(axis=1), 1, atol=1e-10)):
            raise ValueError("invalid policy covariance or benchmark matrix")
        self.covariance = cov
        self.benchmarks = bm
        lower = np.linalg.cholesky(cov)
        self.means = cp.Parameter(cov.shape[0])
        self.weights = []
        self.problems = []
        for benchmark in bm:
            weight = cp.Variable(cov.shape[0])
            active = weight - benchmark
            problem = cp.Problem(
                cp.Maximize(self.means @ active),
                [cp.sum(weight) == 1,
                 weight >= (1 - BAND) * benchmark,
                 weight <= (1 + BAND) * benchmark,
                 cp.norm(lower.T @ active) <= TE_CONSTRAINT],
            )
            self.weights.append(weight)
            self.problems.append(problem)
        self.last_weights = None
        self.solves = 0
        self.max_te_excess = 0.0
        self.max_box_excess = 0.0
        self.max_budget_error = 0.0

    def solve(self, mean: np.ndarray) -> np.ndarray:
        """Return each optimal portfolio's expected excess return under this draw."""
        mean = np.asarray(mean, dtype=float)
        if mean.shape != (self.covariance.shape[0],) or not np.isfinite(mean).all():
            raise ValueError("invalid expected-return vector")
        self.means.value = mean
        values = np.empty(len(self.benchmarks))
        fitted = np.empty_like(self.benchmarks)
        for i, (benchmark, weight, problem) in enumerate(
                zip(self.benchmarks, self.weights, self.problems)):
            problem.solve(solver=self.solver, warm_start=True, **OPTIONS[self.solver])
            if problem.status != cp.OPTIMAL or weight.value is None:
                raise RuntimeError(f"policy solve failed for {MANDATES[i]}: {problem.status}")
            w = np.asarray(weight.value, dtype=float)
            active = w - benchmark
            te = float(np.sqrt(active @ self.covariance @ active))
            box_excess = max(float(np.max((1 - BAND) * benchmark - w)),
                             float(np.max(w - (1 + BAND) * benchmark)), 0.0)
            budget_error = abs(float(w.sum()) - 1.0)
            if te > TE_CONSTRAINT + 2e-7 or box_excess > 2e-7 or budget_error > 2e-7:
                raise RuntimeError(f"policy constraints violated for {MANDATES[i]}: "
                                   f"TE={te}, box={box_excess}, budget={budget_error}")
            fitted[i] = w
            values[i] = float(mean @ w)
            self.solves += 1
            self.max_te_excess = max(self.max_te_excess, te - TE_CONSTRAINT)
            self.max_box_excess = max(self.max_box_excess, box_excess)
            self.max_budget_error = max(self.max_budget_error, budget_error)
        self.last_weights = fitted
        return values


def _init_worker(covariance: np.ndarray, benchmarks: np.ndarray) -> None:
    """Give each process its own parameterized CVXPY problems."""
    global _WORKER_SOLVER
    _WORKER_SOLVER = PolicySolver(covariance, benchmarks, "MOSEK")


def _solve_draw(means: np.ndarray):
    """Solve all estimators and mandates for one paired bootstrap draw."""
    values = np.stack([_WORKER_SOLVER.solve(mu) for mu in means])
    return values, (_WORKER_SOLVER.max_te_excess, _WORKER_SOLVER.max_box_excess,
                    _WORKER_SOLVER.max_budget_error)


def _plot_policy(table: pd.DataFrame, cash: float, output: Path) -> None:
    """Plot the two estimators over both investable policy-benchmark sequences."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter
    from . import style as es

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3), sharex=True, sharey=True)
    colors = {"raw": es.ORANGE, "matf": es.BLUE}
    for ax, arm, title in zip(axes, ("raw", "matf"),
                              ("(A) Historical means", "(B) MATF-CMAs")):
        for suffix, label, marker, alpha in (
                ("w/o Alts", "Without alternatives", "o", 0.10),
                ("with Alts", "With alternatives", "s", 0.22)):
            family = table.loc[[name for name in MANDATES if name.endswith(suffix)]]
            x = family["benchmark_vol"].to_numpy()
            order = np.argsort(x)
            x = x[order]
            median = family[f"{arm}_p50"].to_numpy()[order] + cash
            low = family[f"{arm}_p05"].to_numpy()[order] + cash
            high = family[f"{arm}_p95"].to_numpy()[order] + cash
            ax.plot(x, median, "-", marker=marker, ms=3.5, lw=1.3,
                    color=colors[arm], label=label)
            ax.fill_between(x, low, high, color=colors[arm], alpha=alpha)
            ax.scatter(
                x, family["common_baseline"].to_numpy()[order] + cash,
                facecolors="white", edgecolors=colors[arm], marker=marker,
                s=18, linewidths=1.0, zorder=5, label="Current CMA optimum")
        ax.axvline(float(table.loc["Balanced with Alts", "benchmark_vol"]),
                   color="#777777", ls=":", lw=0.8)
        ax.set_title(title, fontsize=9, pad=4)
        ax.set_xlabel("Policy benchmark volatility (annual)", fontsize=8.5)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        es.style_axis(ax, grid_axis="y", fontsize=8)
    axes[0].set_ylabel("Optimized expected total return", fontsize=8.5)
    handles = [Line2D([], [], color=es.GRAY, lw=1.3, marker="o", ms=3.5),
               Line2D([], [], color=es.GRAY, lw=1.3, marker="s", ms=3.5),
               Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=es.GRAY, mew=1.0),
               Line2D([], [], ls="none", marker="s", ms=4.5, mfc="white", mec=es.GRAY, mew=1.0)]
    labels = ["Median, without alternatives", "Median, with alternatives",
              "Current CMA optimum, without alternatives", "Current CMA optimum, with alternatives"]
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=7.0, frameon=False,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.5, handletextpad=0.5,
               borderaxespad=0.0, labelspacing=0.3)
    fig.subplots_adjust(top=0.835, bottom=0.13, left=0.10, right=0.99, wspace=0.12)
    fig.savefig(output / "frontier_precision.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def policy_paths(centered, covariance, benchmarks, solver, workers):
    """Reoptimise each mandate for every draw, tracking the largest constraint violations."""
    n_draws = len(centered["matf"])
    paths = {name: np.empty((n_draws, len(MANDATES))) for name in ARMS}
    max_errors = np.zeros(3)
    start = time.monotonic()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(covariance, benchmarks)) as pool:
            items = (np.stack([centered[name][b] for name in ARMS]) for b in range(n_draws))
            for b, (values, errors) in enumerate(pool.map(_solve_draw, items, chunksize=20)):
                for j, name in enumerate(ARMS):
                    paths[name][b] = values[j]
                max_errors = np.maximum(max_errors, errors)
                if (b + 1) % 1000 == 0 or b + 1 == n_draws:
                    print(f"Policy draws: {b+1}/{n_draws}; {time.monotonic()-start:.1f}s",
                          flush=True)
    else:
        for b in range(n_draws):
            for name in ARMS:
                paths[name][b] = solver.solve(centered[name][b])
            max_errors = np.maximum(max_errors, [solver.max_te_excess, solver.max_box_excess,
                                                  solver.max_budget_error])
            if (b + 1) % 1000 == 0 or b + 1 == n_draws:
                print(f"Policy draws: {b+1}/{n_draws}; {time.monotonic()-start:.1f}s", flush=True)
    table = summarize_paths(paths, np.arange(len(MANDATES), dtype=float))
    table.index = pd.Index(MANDATES, name="mandate")
    return table, paths, max_errors


def fit_model(inputs):
    """Require paired quarterly histories with the audited economic means."""
    panel = build_common_horizon(inputs, frequency="QE")
    if not panel.audit.get("economic_means_verified"):
        raise ValueError("Exhibit 9 requires audited economic means")
    expected = pd.period_range("2008Q1", "2026Q2", freq="Q")
    if not panel.assets.index.to_period("Q").equals(expected):
        raise ValueError("Exhibit 9 requires the 74 common quarters from 2008 Q1 to 2026 Q2")
    estimator = BootstrapEstimators(inputs, panel.assets, panel.factors)
    if estimator.config["covar_estimation_spec.solver"] != "MOSEK":
        raise ValueError("The licensed calibration must specify MOSEK")
    return panel, estimator


def baseline_portfolios(inputs):
    """Cross-check the independent CVXPY and OptimalPortfolios solutions before fitting draws."""
    covar, means, cash = build_moments(inputs)
    weights = [get_benchmark(inputs, name) for name in MANDATES]
    benchmarks = np.stack([value.to_numpy() for value in weights])
    solver = PolicySolver(covar.to_numpy(), benchmarks, "MOSEK")
    baseline = solver.solve(means.to_numpy())
    reference = np.stack([solve_mandate(covar, means, book, solver="MOSEK").to_numpy()
                          for book in weights])
    np.testing.assert_allclose(solver.last_weights, reference, atol=5e-5, rtol=0)
    return solver, baseline, means.to_numpy(), cash


def solve_seed(arrays, solver, baseline, mu0, workers):
    """Use one common centre and the same paired draws for each estimator."""
    centered = {}
    for arm in ARMS:
        centered[arm] = center_bootstrap(arrays[f"means_{arm}"], arrays[f"baseline_{arm}"], mu0)
        np.testing.assert_allclose(centered[arm].mean(axis=0), mu0, rtol=0, atol=2e-14)
    cov, bm = solver.covariance, solver.benchmarks
    table, paths, errors = policy_paths(centered, cov, bm, solver, workers)
    table.insert(0, "benchmark_vol", np.sqrt(np.einsum("bi,ij,bj->b", bm, cov, bm)))
    table["common_baseline"] = baseline
    return table, paths, errors


def build(inputs, run):
    """Refit all three publication seeds. Only seed 42 supplies the chart."""
    solver, baseline, mu0, cash = baseline_portfolios(inputs)
    panel, estimator = fit_model(inputs)
    stability = []
    for seed in (42, 43, 44):
        folder = run.output / "bootstrap" / f"seed{seed}"
        folder.mkdir(parents=True)
        spec = Draws(seed, run.workers)
        started = time.monotonic()
        print(f"Exhibit 9: fitting seed {seed}", flush=True)
        arrays = estimate_draws(panel, estimator, spec, folder)
        table, paths, errors = solve_seed(arrays, solver, baseline, mu0, spec.workers)
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError(f"Invalid policy bands for seed {seed}")
        table.to_csv(folder / "policy_bands.csv")
        np.savez_compressed(folder / "policy_paths.npz", **paths)
        if seed == 42:
            _plot_policy(table, cash, run.figures)
            table.to_csv(run.tables / "ex09_policy_bands.csv")
        stability.append(table.assign(seed=seed))
        _write_json(folder / "run_manifest.json", {
            "snapshot": inputs.tag, "input_hashes": inputs.manifest["file_sha256"],
            "seed": seed, "workers": spec.workers, "draws": spec.draws, "block_quarters": spec.block,
            "panel_audit": panel.audit, "estimator": estimator.spec_dict, "center": mu0,
            "cash": cash, "solver": solver.solver, "options": OPTIONS[solver.solver],
            "band": BAND, "tracking_error": TE_CONSTRAINT, "max_constraint_errors": errors,
            "elapsed_seconds": time.monotonic() - started,
            "outputs": {path.name: sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()},
        })
    pd.concat(stability).to_csv(run.checks / "policy_stability.csv")
