"""Produce the four handbook figures from the seeded HCGL example and its public report."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from examples.methods import factor_covariance_hcgl as example
from factormodels import FactorCovarEstimator, prepare_snapshot_diagnostics
from factormodels.reports.covariance import plot_covariance_snapshot


def produce(directory: Path, configuration: dict) -> dict[str, bool]:
    """Render the variance split and the empirical snapshot at the example cutoff.

    Args:
        directory: Empty preview directory outside the source tree.
        configuration: Seed, information date, sampling, spans and residual policy.

    Returns:
        Numerical checks from the variance exhibit and the matching snapshot.

    Raises:
        ValueError: If the example settings or expected report titles differ.
    """
    if configuration["seed"] != example.SEED or configuration["cutoff"] != example.AS_OF:
        raise ValueError("The registry must use the example seed and cutoff")
    # The example sets rcParams for its own exhibit. Keep the report's defaults intact.
    with plt.rc_context():
        checks = example.exhibit(directory / "hcgl_variance_split.png")["checks"]

    prices, returns = example.simulated_panel(example.SEED)
    history = example.history_through(prices, returns, example.AS_OF)
    model = FactorCovarEstimator(
        lasso_model=example.hcgl_model(),
        factor_returns_freq=configuration["factor_returns_freq"],
        factor_covar_span=configuration["factor_covar_span"],
        residual_type=configuration["residual_type"],
    )
    snapshot = model.fit_current(**history)
    checks["cutoff"] = snapshot.cutoff == pd.Timestamp(example.AS_OF)
    checks["assets"] = snapshot.loadings.index.tolist() == example.ASSETS
    checks["factors"] = snapshot.loadings.columns.tolist() == example.FACTORS
    diagnostics = prepare_snapshot_diagnostics(snapshot, alpha_span=configuration["alpha_span"])
    figures = plot_covariance_snapshot(snapshot, diagnostics=diagnostics)
    titles = {
        "Factor correlations / vols": "snapshot_factor_correlations",
        "Clusters": "snapshot_clusters",
        "Universe betas": "snapshot_loadings",
    }
    try:
        for title, name in titles.items():
            matches = [fig for fig in figures if title in fig.get_suptitle()]
            if len(matches) != 1:
                raise ValueError(f"Expected one report figure for {title!r}, found {len(matches)}")
            figure = matches[0]
            # Format the handbook copy only. Keep the report data and its field names intact.
            if name == "snapshot_loadings":
                stats = figure.axes[1]
                labels = {
                    "r2": "R²",
                    "total_vol": "Total volatility",
                    "resid_vol": "Residual volatility",
                    "stat_alpha": "Statistical alpha",
                }
                stats.set_xticks(stats.get_xticks(), [labels[tick.get_text()] for tick in stats.get_xticklabels()])
            elif name == "snapshot_factor_correlations":
                for cell in figure.axes[0].texts:
                    if cell.get_text() == "-0.00":
                        cell.set_text("0.00")
            figure.savefig(directory / f"{name}.png", dpi=150)
    finally:
        for figure in figures:
            plt.close(figure)
    return checks
