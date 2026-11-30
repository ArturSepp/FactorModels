"""Bootstrap sampling dispersion of the eight investable MATF-CMA policy mandates.

Reuse the paired, refitted mean estimates of run_bootstrap_common_horizon, but
re-optimize each draw with the mandate's actual benchmark, +/-50% individual
weight bands, full investment, and 1.5% annual tracking-error limit. The x axis
is the fixed volatility of each policy benchmark, not an optimization risk cap.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time

import cvxpy as cp
import numpy as np
import pandas as pd

from local_path import load_cma_data
from run_bootstrap_common_horizon import ARMS, center_bootstrap, summarize_paths, _load_inputs


SOLVER = os.environ.get("MATF_CMA_SOLVER", "CLARABEL")
SOLVER_OPTIONS = ({"mosek_params": {"MSK_IPAR_NUM_THREADS": 1, "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": 1e-9, "MSK_DPAR_INTPNT_CO_TOL_PFEAS": 1e-9, "MSK_DPAR_INTPNT_CO_TOL_DFEAS": 1e-9}} if SOLVER == "MOSEK"
                  else {"tol_gap_abs": 1e-9, "tol_feas": 1e-9, "max_iter": 200})
BAND = 0.50
TE_CONSTRAINT = 0.015
MANDATES = ("Income w/o Alts", "Low w/o Alts", "Balanced w/o Alts", "Growth w/o Alts",
            "Income with Alts", "Low with Alts", "Balanced with Alts", "Growth with Alts")
BALANCED = MANDATES.index("Balanced with Alts")


# run_optimisation.build_moments imports the entire optimalportfolios package,
# which stalls for several minutes on this Windows host. Reproduce its three
# snapshot formulas exactly here, then validate the optimized weights against
# the existing eight-mandate frozen output before processing any draws.
def _snapshot_moments(inputs):
    """Return the exact paper SAA covariance, excess CMAs, and cash rate."""
    assets = inputs.assets
    betas = inputs.betas.to_numpy()
    covariance = (betas @ inputs.factor_covar.to_numpy() @ betas.T
                  + np.diag(assets["resid_vol"].to_numpy() ** 2))
    means = (assets["factor_excess_cma"]
             + assets["w_paper"] * assets["alpha"]).to_numpy()
    return covariance, means, float(assets["rf_rate"].iloc[0])


class PolicySolver:
    """Reuse one DPP program per benchmark under the published SAA constraints."""

    def __init__(self, covariance: np.ndarray, benchmarks: np.ndarray):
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
            problem.solve(solver=SOLVER, warm_start=True, **SOLVER_OPTIONS)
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


_WORKER_SOLVER = None


def _init_worker(covariance: np.ndarray, benchmarks: np.ndarray) -> None:
    """Give each process its own parameterized CVXPY problems."""
    global _WORKER_SOLVER
    _WORKER_SOLVER = PolicySolver(covariance, benchmarks)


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
    import exhibit_style as es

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
    es.apply_public_labels(fig)
    fig.savefig(output / "frontier_precision.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output / "frontier_precision.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def run(source: Path, output: Path, workers: int, draws: int | None, export: bool) -> None:
    """Validate cached estimator draws, solve policy portfolios, and export the figure."""
    setup_start = time.monotonic()
    source = source.resolve()
    output = output.resolve()
    if output == source:
        raise ValueError("policy outputs must not overwrite the historical frontier cache")
    if not (source / "run_manifest.json").exists():
        raise ValueError(
            f"no estimator draws in {str(source)!r}. Run run_bootstrap_common_horizon.py with --output "
            f"{str(source)!r} first; it refits the estimators on the asset return panel and the factor "
            f"NAVs, which are licensed inputs and not part of the public snapshot.")
    old = json.loads((source / "run_manifest.json").read_text(encoding="utf-8"))
    cache = source / "estimator_draws.npz"
    digest = sha256(cache.read_bytes()).hexdigest()
    if digest != old["estimator_cache_sha256"] or old["snapshot"] != _load_inputs().tag:
        raise ValueError("estimator cache hash or current snapshot mismatch")
    inputs = _load_inputs()
    print(f"Loaded current snapshot; setup {time.monotonic()-setup_start:.1f}s", flush=True)
    if inputs.tag != old["snapshot"]:
        raise ValueError("loaded snapshot does not match the estimator cache")
    covariance, mu0, cash = _snapshot_moments(inputs)
    assets = inputs.assets.index
    cma_data = load_cma_data()
    benchmarks = np.stack([cma_data.get_benchmark_weights(mandate).loc[assets].to_numpy()
                           for mandate in MANDATES])
    solver = PolicySolver(covariance, benchmarks)
    benchmark_vol = np.sqrt(np.einsum("bi,ij,bj->b", benchmarks, covariance, benchmarks))
    baseline = solver.solve(mu0)
    print(f"Solved fixed-center policies; setup {time.monotonic()-setup_start:.1f}s", flush=True)
    # This frozen result was produced by run_optimisation.solve_mandate through
    # optimalportfolios.wrapper_maximise_alpha_over_tre. It independently checks
    # all eight policy solutions without re-importing the full package here.
    reference_path = Path(__file__).resolve().parent / "table_data" / "supporting" / "mandates__weights.csv"
    if reference_path.exists():
        reference = pd.read_csv(reference_path, index_col=0).loc[assets, MANDATES]
        if not np.allclose(solver.last_weights, reference.to_numpy().T, atol=5e-5, rtol=0):
            errors = np.max(np.abs(solver.last_weights - reference.to_numpy().T), axis=1)
            raise ValueError(f"policy solver differs from saved SAA weights: {dict(zip(MANDATES, errors))}")
    else:
        # the saved SAA weights are a private table of the manuscript build
        print("saved SAA weights not in this checkout; the independent SAA check is skipped", flush=True)
    with np.load(cache, allow_pickle=False) as stored:
        print(f"Independent SAA check {'passed' if reference_path.exists() else 'skipped'}; setup {time.monotonic()-setup_start:.1f}s", flush=True)
        n_draws = old["draws"] if draws is None else draws
        if n_draws < 2 or n_draws > old["draws"]:
            raise ValueError("requested draw count is outside cached estimates")
        centered = {}
        input_centers = {}
        removed_drift = {}
        for arm in ARMS:
            means = stored[f"means_{arm}"][:n_draws]
            full = stored[f"baseline_{arm}"]
            if means.shape != (n_draws, len(mu0)) or full.shape != mu0.shape:
                raise ValueError(f"invalid estimator cache shape for {arm}")
            centered[arm] = center_bootstrap(means, full, mu0)
            input_centers[arm] = means.mean(axis=0).tolist()
            removed_drift[arm] = (means.mean(axis=0) - full).tolist()
            np.testing.assert_allclose(centered[arm].mean(axis=0), mu0, rtol=0, atol=2e-14)
    output.mkdir(parents=True, exist_ok=True)
    print(f"Estimator draws loaded; setup {time.monotonic()-setup_start:.1f}s", flush=True)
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
    table.insert(0, "benchmark_vol", benchmark_vol)
    table["common_baseline"] = baseline
    table.to_csv(output / "policy_bands.csv")
    np.savez_compressed(output / "policy_paths.npz", benchmark_vol=benchmark_vol,
                        baseline=baseline, **paths)
    headline = table.loc["Balanced with Alts"]
    manifest = {"design": "eight benchmark-relative investable mandates",
                "constraints": {"band": BAND, "tracking_error": TE_CONSTRAINT,
                                "full_investment": True},
                "snapshot": inputs.tag, "source_estimator_cache": str(cache),
                "source_cache_sha256": digest, "draws": n_draws, "source_seed": old["seed"],
                "source_block_quarters": old["block_quarters"], "workers": workers,
                "solver": SOLVER, "solver_options": SOLVER_OPTIONS, "mandates": MANDATES,
                "covariance_fixed": True, "mean_center": mu0.tolist(),
                "centering_method": "empirical_bootstrap_mean",
                "input_bootstrap_mean": input_centers,
                "removed_input_drift_from_full_sample": removed_drift,
                "centering_code_sha256": sha256(
                    (Path(__file__).parent / "run_bootstrap_common_horizon.py").read_bytes()).hexdigest(),
                "headline": {"mandate": "Balanced with Alts",
                             "benchmark_vol": float(headline["benchmark_vol"]),
                             "raw_width": float(headline["raw_width"]),
                             "matf_width": float(headline["matf_width"]),
                             "ratio": float(headline["ratio"]),
                             "baseline_pe_weight": float(solver.last_weights[BALANCED, list(assets).index("MP503001 Index")])
                             if solver.last_weights is not None else None},
                "max_constraint_errors": max_errors.tolist(),
                "elapsed_seconds": time.monotonic()-start,
                "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest()}
    # Baseline weights were overwritten by serial draws; recover the fixed-center
    # PE position directly for the audit manifest.
    solver.solve(mu0)
    manifest["headline"]["baseline_pe_weight"] = float(
        solver.last_weights[BALANCED, list(assets).index("MP503001 Index")])
    _plot_policy(table, cash, output)
    manifest["outputs_sha256"] = {name: sha256((output / name).read_bytes()).hexdigest()
                                  for name in ("policy_bands.csv", "policy_paths.npz",
                                               "frontier_precision.pdf", "frontier_precision.png")}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                               encoding="utf-8")
    if export:
        target = Path(__file__).resolve().parents[1] / "paper" / "figures"
        for name in ("frontier_precision.pdf", "frontier_precision.png"):
            shutil.copyfile(output / name, target / name)
            if sha256((target / name).read_bytes()).hexdigest() != manifest["outputs_sha256"][name]:
                raise ValueError(f"paper figure export mismatch: {name}")
    print(json.dumps(manifest["headline"], indent=2), flush=True)


def main() -> None:
    """Parse paper replication paths and run the policy experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--draws", type=int, default=None)
    parser.add_argument("--export-paper-figure", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be at least one")
    run(args.source, args.output, args.workers, args.draws, args.export_paper_figure)


if __name__ == "__main__":
    main()
