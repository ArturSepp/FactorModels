"""Conditional GLS on the common 17 sleeves, including independent interval checks."""
import json
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm
from factormodels.gls_diagnostic import (
    CmaDiagnosticInputs, compute_cma_diagnostics, compute_conditional_gls_intervals,
)

from . import style as es
from .style import write_rows

UNIVERSE = 'common17'  # the 17 sleeves with a survey line
ALPHA_WEIGHT = 0.0  # credited-alpha multiplier a of the audit
# row order and labels of the article's provider-decomposition exhibit
FORECAST_LABELS: Dict[str, str] = {'MATF': 'MATF', 'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D',
                                   'Consensus': 'Consensus (43 advisors)'}
SHARE_FORECASTS: List[str] = ['B', 'MATF']  # observed shares of S2_h printed beside the visibility
FACTOR_ORDER: List[str] = ['Equity', 'Rates', 'Credit IG', 'Credit HY', 'Credit EM', 'Carry FX', 'Inflation',
                           'Commodities', 'Private Equity', 'Rates Vol', 'Fx']
TOLERANCE = 1e-8
# the six premia of the article's provider-decomposition exhibit, in its column order
PANEL_FACTORS: List[str] = ['Equity', 'Rates', 'Credit IG', 'Credit HY', 'Credit EM', 'Private Equity']
CLAIM_FORECAST = 'MATF'  # forecast whose premium Section A quotes across credited-alpha multipliers
CLAIM_FACTOR = 'Commodities'
CLAIM_ALPHA_WEIGHTS: List[float] = [0.0, 0.5, 1.0]
HALF_WIDTH_TARGET = 0.01  # reporting target of Section A: one percentage point per annum, as a decimal


def audit_view(inputs, ids, provider, base, alpha_weight):
    """Estimate an audit view and check the intervals independently against statsmodels."""
    assets = inputs.assets
    universe = UNIVERSE
    admission = assets.w_paper * assets.alpha
    view = f"{universe}_{provider}_credited_alpha_{alpha_weight:g}"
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
            held_at_matf=[],
            source_file_sha256=inputs.manifest.get("file_sha256", {})))
    audit = compute_cma_diagnostics(data)
    ci = compute_conditional_gls_intervals(data)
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
    factors = ci.factors.rename_axis("factor").reset_index()
    return audit, factors.assign(provider=provider, alpha_weight=alpha_weight), check


def residual_visibility(audits) -> pd.DataFrame:
    """Per sleeve: name, asset class, visibility, expected share, and observed shares of S2_h."""
    leverages: Dict[str, pd.Series] = {}
    share_forecasts = [f for f in SHARE_FORECASTS if f in audits]
    for forecast in audits:
        refits = audits[forecast].factor_leave_one_out
        by_asset = refits.groupby('excluded_asset', sort=False)['gls_leverage']
        if (by_asset.max() - by_asset.min()).abs().max() > TOLERANCE:
            raise ValueError(f"leverage differs across factors for forecast {forecast!r}")
        leverages[forecast] = by_asset.first()
    leverage = pd.DataFrame(leverages)
    if leverage.sub(leverage.iloc[:, 0], axis=0).abs().max().max() > TOLERANCE:
        raise ValueError('leverage must be the same for every forecast on a common loading matrix')
    reference = audits[share_forecasts[0]]
    assets = reference.assets
    nu = reference.summary["residual_dimension"]
    table = assets[['sleeve', 'asset_class']].copy()
    table['visibility'] = 1.0 - leverage.iloc[:, 0].reindex(table.index)
    if table['visibility'].isna().any() or abs(table['visibility'].sum() - nu) > TOLERANCE:
        raise ValueError(f"visibilities must sum to the residual dimension {nu}, got {table['visibility'].sum()!r}")
    table['expected_share'] = table['visibility'] / nu
    for forecast in share_forecasts:
        shares = audits[forecast].assets["residual_share"].reindex(table.index)
        if abs(shares.sum() - 1.0) > TOLERANCE:
            raise ValueError(f"residual shares of forecast {forecast!r} must sum to one, got {shares.sum()!r}")
        table[f"share_{forecast}"] = shares
    return table


def interval_half_widths(intervals, audits) -> pd.DataFrame:
    """Per forecast: S2_h and the half-widths of the conditional intervals, one column per factor."""
    intervals = intervals[intervals.alpha_weight == ALPHA_WEIGHT]
    if set(intervals['status']) != {'conditional_working_model'}:
        raise ValueError(f"unexpected interval status, got {sorted(set(intervals['status']))}")
    intervals = intervals.assign(half_width=(intervals['upper'] - intervals['lower']) / 2.0)
    table = intervals.pivot(index='provider', columns='factor', values='half_width')
    forecasts = list(audits)
    missing = [name for name in FACTOR_ORDER if name not in table.columns] + [f for f in forecasts if f not in table.index]
    if missing or table.shape != (len(forecasts), len(FACTOR_ORDER)):
        raise ValueError(f"interval table does not match the audit universe, missing {missing}, shape {table.shape}")
    table = table.loc[forecasts, FACTOR_ORDER]
    scores = {key: value.summary["residual_sharpe2"] for key, value in audits.items()}
    table.insert(0, 'residual_sharpe2', pd.Series(scores))
    return table


def implied_intervals(intervals, calibrated,
                                  factors: Optional[List[str]] = None,  # default: PANEL_FACTORS
                                  alpha_weight: float = ALPHA_WEIGHT  # credited-alpha multiplier a
                                  ) -> pd.DataFrame:
    """Per factor and forecast: implied premium, interval bounds, calibrated premium, exclusion flag.

    Annual decimals. excludes is True when the interval does not contain the calibrated premium.
    """
    factors = PANEL_FACTORS if factors is None else factors
    intervals = intervals[intervals.alpha_weight == alpha_weight]
    if intervals.empty or set(intervals['status']) != {'conditional_working_model'}:
        raise ValueError(f"unexpected interval rows at alpha_weight {alpha_weight!r}, "
                         f"got status {sorted(set(intervals['status']))}")
    missing = [factor for factor in factors if factor not in calibrated.index]
    if missing:
        raise ValueError(f"calibrated premia not found, got {missing!r}")
    forecasts = list(intervals.provider.unique())
    wanted = [(factor, forecast) for factor in factors for forecast in forecasts]
    table = intervals.rename(columns={'provider': 'forecast'}).set_index(['factor', 'forecast'])
    absent = [pair for pair in wanted if pair not in table.index]
    if absent or table.index.duplicated().any():
        raise ValueError(f"interval rows do not match the audit views, missing {absent}")
    table = table.loc[wanted, ['estimate', 'lower', 'upper']].reset_index()
    if ((table['lower'] > table['estimate']) | (table['estimate'] > table['upper'])).any():
        raise ValueError('interval bounds must bracket the implied premium')
    table = table.assign(calibrated=table['factor'].map(calibrated))
    table = table.assign(excludes=(table['lower'] > table['calibrated']) | (table['upper'] < table['calibrated']))
    return table


def plot_implied_premia_intervals(table: pd.DataFrame) -> plt.Figure:
    """One panel per factor: implied premium and conditional interval per forecast, percent per annum.

    The dashed line marks the calibrated premium. A filled marker denotes an interval that excludes it.
    """
    factors = list(table['factor'].unique())
    forecasts = list(table['forecast'].unique())
    if len(factors) != 6:
        raise ValueError(f"the figure has six panels, got {len(factors)} factors")
    positions = np.arange(len(forecasts))[::-1]  # first forecast on top
    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(7.2, 4.7), sharex=True, sharey=True)  # near print width
    for ax, factor in zip(axes.flat, factors):
        rows = table[table['factor'] == factor].set_index('forecast').loc[forecasts]
        estimate = 1e2 * rows['estimate'].to_numpy()
        lower = 1e2 * rows['lower'].to_numpy()
        upper = 1e2 * rows['upper'].to_numpy()
        calibrated = 1e2 * rows['calibrated'].iloc[0]
        ax.axvline(calibrated, color='black', lw=1.0, ls='--', zorder=2)
        for excludes, color, face in ((True, es.BLUE, es.BLUE), (False, es.GRAY, 'white')):
            mask = (rows['excludes'] == excludes).to_numpy()
            if mask.any():
                ax.errorbar(estimate[mask], positions[mask],
                            xerr=[(estimate - lower)[mask], (upper - estimate)[mask]],
                            fmt='o', color=color, markerfacecolor=face, markeredgecolor=color,
                            elinewidth=1.6, capsize=2.5, markersize=5.5, zorder=3)
        ax.set_title(es.factor_label(factor), loc='left', fontsize=9)
        ax.set_title(f"calibrated {calibrated:.2f}%", loc='right', fontsize=7.5, color=es.GRAY)
        ax.set_ylim(-0.6, len(forecasts) - 0.4)
        es.style_axis(ax=ax, grid_axis='x', fontsize=8)
    axes[0, 0].set_yticks(positions)
    axes[0, 0].set_yticklabels(forecasts)
    for ax in axes[1, :]:
        ax.set_xlabel('Implied premium, % per annum', fontsize=8)
    handles = [Line2D([], [], marker='o', color=es.BLUE, markerfacecolor=es.BLUE, lw=1.6, markersize=5.5,
                      label='Interval excludes the calibrated premium'),
               Line2D([], [], marker='o', color=es.GRAY, markerfacecolor='white', lw=1.6, markersize=5.5,
                      label='Interval includes the calibrated premium'),
               Line2D([], [], color='black', lw=1.0, ls='--', label='Calibrated premium')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    return fig


def build_interval_claims(points, half_widths, intervals, calibrated) -> Dict[str, object]:
    """The numbers that Section A quotes from the figure, in percent per annum."""
    columns = ['estimate', 'lower', 'upper', 'calibrated']
    percent = points.copy()
    percent[columns] = 1e2 * percent[columns]
    excluded = percent[percent['excludes']]
    claims: Dict[str, object] = {
        'universe': UNIVERSE,
        'alpha_weight': ALPHA_WEIGHT,
        'unit': 'percent per annum',
        'intervals': int(len(percent)),
        'intervals_excluding_calibrated': int(len(excluded)),
        'excluded_pairs': [f"{row['factor']}: {row['forecast']}" for _, row in excluded.iterrows()],
        'rows': json.loads(percent.to_json(orient='records')),
    }
    by_alpha_weight: Dict[str, Dict[str, float]] = {}
    for alpha_weight in CLAIM_ALPHA_WEIGHTS:
        rows = implied_intervals(intervals, calibrated, factors=[CLAIM_FACTOR],
                                             alpha_weight=alpha_weight)
        row = rows[rows['forecast'] == CLAIM_FORECAST].iloc[0]
        by_alpha_weight[f"{alpha_weight:g}"] = {column: float(1e2 * row[column]) for column in columns}
    claims[f"{CLAIM_FORECAST}_{CLAIM_FACTOR}_by_alpha_weight"] = by_alpha_weight
    claims['premia_with_half_width_below_one_pp'] = {
        forecast: [factor for factor in FACTOR_ORDER if half_widths.loc[forecast, factor] < HALF_WIDTH_TARGET]
        for forecast in half_widths.index}
    return claims


def write_visibility(table, output_dir):
    """Write only the available forecast shares."""
    source = "% Source: common17, credited alpha 0, Exhibit S1."
    share_forecasts = [f for f in SHARE_FORECASTS if f"share_{f}" in table]
    rows: List[str] = []
    previous_class = None
    for _, row in table.iterrows():
        if previous_class is not None and row['asset_class'] != previous_class:
            rows.append('\t\t\t\\midrule')
        previous_class = row['asset_class']
        shares = ' & '.join(f"{100.0 * row[f'share_{forecast}']:.1f}" for forecast in share_forecasts)
        rows.append(f"\t\t\t{row['sleeve']} & {row['visibility']:.2f} & {100.0 * row['expected_share']:.1f} & {shares} \\\\")
    header = ['% ===== tab:residual_visibility rows =====', source,
              f"% Columns: sleeve, visibility (P_perp)_ii, expected share (%), share of S2_h (%) for {', '.join(share_forecasts)}."]
    write_rows(rows=rows, header=header, file_name='exhibit_residual_visibility.tex', output_dir=output_dir)


def write_intervals(table, output_dir):
    """Render the rows of S2 panel A."""
    source = "% Source: common17, credited alpha 0, Exhibit S2."
    rows = []
    for forecast, label in FORECAST_LABELS.items():
        if forecast not in table.index:
            continue  # licensed provider vector, absent from this audit
        half_widths = ' & '.join(f"{100.0 * table.loc[forecast, factor]:.2f}" for factor in FACTOR_ORDER)
        rows.append(f"\t\t\t{label} & {table.loc[forecast, 'residual_sharpe2']:.2f} & {half_widths} \\\\")
    header = ['% ===== tab:interval_half_widths rows =====', source,
              f"% Columns: forecast, S2_h, half-width (pp) for {', '.join(FACTOR_ORDER)}."]
    write_rows(rows=rows, header=header, file_name='exhibit_interval_half_widths.tex', output_dir=output_dir)


def build(inputs, vectors, held, selected, run):
    """Fit only the views used in S1, S2 and their text claims."""
    ids = inputs.assets.index.difference(held, sort=False)
    if len(ids) != 17:
        raise ValueError("The common comparison requires 17 sleeves")
    audits, frames, checks = {}, [], []
    for name, base in vectors.items():
        weights = CLAIM_ALPHA_WEIGHTS if name == CLAIM_FORECAST and "S2" in selected else [0.]
        for weight in weights:
            audit, rows, check = audit_view(inputs, ids, name, base, weight)
            if weight == 0:
                audits[name] = audit
            frames.append(rows)
            checks.append(check)
    pd.DataFrame(checks).to_csv(run.checks / "gls_validation.csv", index=False)
    panels = {}
    if "S1" in selected:
        visibility = residual_visibility(audits)
        write_visibility(visibility, run.figures)
        panels["S1"] = {"sleeves": visibility}
    if "S2" in selected:
        intervals = pd.concat(frames, ignore_index=True)
        widths = interval_half_widths(intervals, audits)
        points = implied_intervals(intervals, inputs.factor_premia)
        if not run.graphics:
            write_intervals(widths, run.figures)
        es.save_figure(plot_implied_premia_intervals(points), "implied_premia_intervals.pdf", run.figures)
        points.to_csv(run.tables / "s2b_implied_premia.csv", index=False)
        claims = build_interval_claims(points, widths, intervals, inputs.factor_premia)
        expected = (36, 9) if run.full else (12, 4)
        if (len(points), int(points.excludes.sum())) != expected:
            raise ValueError("S2B interval coverage differs from the calibration")
        (run.checks / "implied_premia_interval_claims.json").write_text(
            json.dumps(claims, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        panels["S2"] = {"forecasts": widths}
    return audits, panels
