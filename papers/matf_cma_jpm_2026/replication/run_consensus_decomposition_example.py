"""
Public example: decompose the 2026 consensus CMAs into MATF risk premia with bands.

For loadings B (N sleeves by K factors), diagonal residual variances D and an excess CMA vector m,
the audit of the paper projects m on B in the D^-1 metric:
    lambda_gls = (B' D^-1 B)^-1 B' D^-1 m,    h = m - B lambda_gls,    S2_h = h' D^-1 h.
lambda_gls are the factor premia implied by m, h is its residual alpha and S2_h its squared Sharpe ratio.
The 95% band of lambda_gls,j has half-width t(nu, 0.975) sqrt(S2_h / nu (B' D^-1 B)^-1_jj) with nu = N - K.
The band is conditional on the fitted risk model and does not measure forecast accuracy.
The residual visibility of sleeve i is one less its GLS leverage, and the visibilities sum to nu.

Every number comes from factormodels: infer_factor_premia (premia, bands, fitted and residual CMA of
each sleeve) and compute_cma_diagnostics (squared Sharpe accounting, residual shares, leverage).
This script reads the public inputs, calls the two functions and formats
  F1  consensus_premia_with_bands.csv, consensus_sharpe_accounting.csv
  F2  consensus_premia_with_bands.png    premium over factor volatility with its band
  F3  consensus_sleeve_residuals.csv, consensus_sleeve_residuals.png
Inputs: the public snapshot data/public/matf_cma_2026 of the 2026 MATF-CMA calibration in USD, annual
arithmetic decimals, read through the shared cma_data loader, which verifies the SHA-256 of every file
against its MANIFEST.json. The example uses the 17 sleeves that have a survey line and the 11 factors.
The MATF forecast is the excess CMA of each sleeve, including its admitted alpha. The Consensus forecast
is the 10-year arithmetic survey average of the sleeve's line (consensus_survey_lines.csv) less the cash
rate. In the decomposition the admitted alpha is not credited (alpha_weight = 0), as in the audit of the
paper. The survey has one line for developed ex-US equity and one for emerging equity, so F3 reports the
sleeves that share a line as one unit.
Entry point: run_local(local=...) under __main__.
Does not belong here: GLS algebra, estimation of the loadings, and any forecast outside the public snapshot.
"""
# packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple
# project
from factormodels.gls_diagnostic import (CmaDiagnosticInputs, CmaDiagnosticResult, GlsPremiaResult,
                                         compute_cma_diagnostics, infer_factor_premia)
from local_path import load_cma_data

DATA_DIR = Path(__file__).resolve().parent / 'data' / 'public'  # folder that holds the public snapshot
PUBLIC_SNAPSHOT = 'matf_cma_2026'
CONSENSUS_FILE = 'consensus_survey_lines.csv'  # survey lines in use, 10-year arithmetic averages
SURVEY_COLUMN = 'arith_10y'
FACTOR_LABELS = {'Fx': 'FX'}  # manuscript spelling
REFERENCE_FORECAST = 'MATF'  # the committee's own CMAs, one forecast per sleeve
SURVEY_FORECAST = 'Consensus'  # survey averages mapped to the sleeves
CONFIDENCE_LEVEL = 0.95
TOLERANCE = 1e-8
# palette and resolution of the manuscript exhibits (replication/exhibit_style.py)
BLUE, ORANGE, GRAY = '#1f77b4', '#ff7f0e', '#7f7f7f'
DPI = 220


class Locals(Enum):
    PREMIA_TABLE = 1
    PREMIA_CHART = 2
    SLEEVE_RESIDUALS = 3


class UnitColumns(str, Enum):
    EXCESS_CMA = 'excess_cma'
    FITTED = 'fitted'
    RESIDUAL = 'residual'
    RESIDUAL_SHARE = 'residual_share'
    VISIBILITY = 'visibility'
    EXPECTED_SHARE = 'expected_share'
    SLEEVES = 'sleeves'


@dataclass(frozen=True)
class PublicInputs:
    betas: pd.DataFrame  # loadings, sleeves by factors
    residual_variances: pd.Series  # annual residual variance of each sleeve
    excess_forecasts: pd.DataFrame  # annual excess CMA, sleeves by forecasts
    factor_covariance: pd.DataFrame  # annual factor covariance
    calibrated_premia: pd.Series  # calibrated MATF premium of each factor
    survey_lines: pd.Series  # survey line behind the consensus forecast of each sleeve
    cash_rate: float  # annual cash rate of the calibration

    def __post_init__(self) -> None:
        sleeves, factors = self.betas.index, self.betas.columns
        for name in ('residual_variances', 'excess_forecasts', 'survey_lines'):
            if not getattr(self, name).index.equals(sleeves):
                raise ValueError(f"{name} must carry the sleeves of the loadings in the same order")
        if not (self.factor_covariance.index.equals(factors) and self.factor_covariance.columns.equals(factors)
                and self.calibrated_premia.index.equals(factors)):
            raise ValueError('factor covariance and calibrated premia must carry the factors of the loadings')
        if not (self.residual_variances > 0.0).all():
            raise ValueError('residual variances must be strictly positive')


def load_public_inputs(data_dir: Path = DATA_DIR,
                       snapshot: str = PUBLIC_SNAPSHOT
                       ) -> PublicInputs:
    """The frozen model inputs of the public snapshot and the two public forecasts, labelled by sleeve and factor."""
    if not (data_dir / snapshot).is_dir():
        raise ValueError(f"public snapshot not found, got {data_dir / snapshot}")
    cma_data = load_cma_data()
    # the loader verifies every file hash and parses the files exactly as the paper's own scripts do
    model = cma_data.load_snapshot(tag=snapshot, snapshots_path=data_dir)
    assets = model.assets
    cash_rates = assets['rf_rate'].unique()
    if len(cash_rates) != 1:
        raise ValueError(f"expected one cash rate, got {cash_rates!r}")
    cash_rate = float(cash_rates[0])

    # survey line of each sleeve from the shared consensus mapping; a sleeve without a line is left out
    lines = pd.Series({ticker: cma_data.HORIZON_MAP[ticker][0] for ticker in assets.index}, dtype=object)
    tickers = lines.index[lines.notna()]
    survey = pd.read_csv(data_dir / snapshot / CONSENSUS_FILE, index_col='category')[SURVEY_COLUMN]
    unknown = sorted(set(lines.loc[tickers]) - set(survey.index))
    if unknown:
        raise ValueError(f"survey lines absent from {CONSENSUS_FILE}, got {unknown!r}")
    forecasts = pd.DataFrame({REFERENCE_FORECAST: assets['factor_excess_cma'] + assets['w_paper'] * assets['alpha'],
                              SURVEY_FORECAST: lines.loc[tickers].map(survey) - cash_rate})

    sleeves = assets.loc[tickers, 'sleeve'].to_numpy()

    def by_sleeve(data):
        """Rows of the sleeves with a survey line, labelled by sleeve name."""
        return data.loc[tickers].set_axis(sleeves, axis=0).rename_axis('sleeve')

    return PublicInputs(betas=by_sleeve(model.betas).rename(columns=FACTOR_LABELS),
                        residual_variances=by_sleeve(assets['resid_vol'].pow(2)).rename('residual_variance'),
                        excess_forecasts=by_sleeve(forecasts),
                        factor_covariance=model.factor_covar.rename(index=FACTOR_LABELS, columns=FACTOR_LABELS)
                        .rename_axis('factor'),
                        calibrated_premia=model.factor_premia.rename(index=FACTOR_LABELS)
                        .rename('calibrated_premium').rename_axis('factor'),
                        survey_lines=by_sleeve(lines).rename('survey_line'),
                        cash_rate=cash_rate)


def decompose_forecast(inputs: PublicInputs,
                       forecast: str = SURVEY_FORECAST
                       ) -> Tuple[GlsPremiaResult, CmaDiagnosticResult]:
    """Implied premia with bands, and the audit accounting, of one forecast."""
    if forecast not in inputs.excess_forecasts.columns:
        raise ValueError(f"unknown forecast, got {forecast!r}, available {inputs.excess_forecasts.columns.tolist()!r}")
    excess_cma = inputs.excess_forecasts[forecast]
    premia = infer_factor_premia(B=inputs.betas,
                                 Omega=inputs.residual_variances,
                                 total_returns=excess_cma + inputs.cash_rate,
                                 cash_rate=inputs.cash_rate,
                                 alpha_weight=0.0,
                                 confidence_level=CONFIDENCE_LEVEL)
    audit = compute_cma_diagnostics(CmaDiagnosticInputs(betas=inputs.betas,
                                                        residual_variances=inputs.residual_variances,
                                                        excess_cma=excess_cma,
                                                        factor_covariance=inputs.factor_covariance,
                                                        factor_premia=inputs.calibrated_premia))
    if audit.summary['accounting_status'] != 'pass':
        raise ValueError(f"audit accounting failed for {forecast!r}, got {audit.summary['accounting_status']!r}")
    gap = (premia.factors['estimate'] - audit.factors['implied_premium']).abs().max()
    if not gap < TOLERANCE:
        raise ValueError(f"the two results disagree on the implied premia of {forecast!r}, got max gap {gap!r}")
    return premia, audit


def build_premia_table(inputs: PublicInputs) -> pd.DataFrame:
    """Per factor: volatility, calibrated premium, and the implied premium with its band for each forecast."""
    table = pd.DataFrame({'factor_volatility': np.sqrt(np.diag(inputs.factor_covariance.to_numpy())),
                          'calibrated_premium': inputs.calibrated_premia},
                         index=inputs.betas.columns)
    for forecast in inputs.excess_forecasts.columns:
        premia, _ = decompose_forecast(inputs=inputs, forecast=forecast)
        table[f"{forecast}_implied"] = premia.factors['estimate']
        table[f"{forecast}_lower"] = premia.factors['lower']
        table[f"{forecast}_upper"] = premia.factors['upper']
    return table


def build_sharpe_table(inputs: PublicInputs) -> pd.DataFrame:
    """Per forecast: residual, systematic and total squared Sharpe ratio, and the unconstrained Sharpe ratio."""
    rows = {}
    for forecast in inputs.excess_forecasts.columns:
        _, audit = decompose_forecast(inputs=inputs, forecast=forecast)
        rows[forecast] = {'residual_sharpe2': audit.summary['residual_sharpe2'],
                          'systematic_sharpe2': audit.summary['implied_systematic_sharpe2'],
                          'total_sharpe2': audit.summary['total_sharpe2'],
                          'unconstrained_sharpe': audit.summary['total_sharpe']}
    return pd.DataFrame(rows).T


def build_reportable_units(inputs: PublicInputs,
                           forecast: str = SURVEY_FORECAST
                           ) -> pd.DataFrame:
    """Per reportable unit: excess CMA, fitted part, residual, share of the residual score and visibility.

    A survey line that spans several sleeves gives one forecast for all of them, so a number per
    sleeve would be an artefact of the mapping. Those sleeves form one unit of the survey forecast:
    returns are averaged with weights proportional to 1 / residual variance, shares and
    visibilities are summed. The average residual of such a unit can be small while its share is
    large, because the share adds the squared standardized residuals of its sleeves.
    Every other forecast is reported sleeve by sleeve.
    """
    premia, audit = decompose_forecast(inputs=inputs, forecast=forecast)
    sleeves = inputs.betas.index
    leverage = audit.factor_leave_one_out.groupby('excluded_asset', sort=False)['gls_leverage']
    if (leverage.max() - leverage.min()).abs().max() > TOLERANCE:
        raise ValueError('the GLS leverage of a sleeve must not depend on the factor')
    nu = audit.summary['residual_dimension']
    by_sleeve = pd.DataFrame({UnitColumns.EXCESS_CMA.value: premia.assets['gls_target'],
                              UnitColumns.FITTED.value: premia.assets['fitted'],
                              UnitColumns.RESIDUAL.value: premia.assets['residual'],
                              UnitColumns.RESIDUAL_SHARE.value: audit.assets['residual_share'],
                              UnitColumns.VISIBILITY.value: 1.0 - leverage.first().reindex(sleeves)},
                             index=sleeves)
    if by_sleeve.isna().any().any():
        raise ValueError(f"incomplete sleeve results for {forecast!r}")
    if abs(by_sleeve[UnitColumns.VISIBILITY.value].sum() - nu) > TOLERANCE:
        raise ValueError(f"visibilities must sum to the residual dimension {nu}, "
                         f"got {by_sleeve[UnitColumns.VISIBILITY.value].sum()!r}")
    if abs(by_sleeve[UnitColumns.RESIDUAL_SHARE.value].sum() - 1.0) > TOLERANCE:
        raise ValueError(f"residual shares must sum to one, got {by_sleeve[UnitColumns.RESIDUAL_SHARE.value].sum()!r}")

    # one unit per sleeve, except for the sleeves of the survey forecast that share a survey line
    unit_of_sleeve = pd.Series(sleeves, index=sleeves)
    if forecast == SURVEY_FORECAST:
        sleeves_per_line = inputs.survey_lines.map(inputs.survey_lines.value_counts())
        unit_of_sleeve = unit_of_sleeve.where(sleeves_per_line == 1, other=inputs.survey_lines)
    precision = 1.0 / inputs.residual_variances
    weights = precision / precision.groupby(unit_of_sleeve, sort=False).transform('sum')
    return_columns = [UnitColumns.EXCESS_CMA.value, UnitColumns.FITTED.value, UnitColumns.RESIDUAL.value]
    additive_columns = [UnitColumns.RESIDUAL_SHARE.value, UnitColumns.VISIBILITY.value]
    units = pd.concat([by_sleeve[return_columns].mul(weights, axis=0).groupby(unit_of_sleeve, sort=False).sum(),
                       by_sleeve[additive_columns].groupby(unit_of_sleeve, sort=False).sum()], axis=1)
    units[UnitColumns.EXPECTED_SHARE.value] = units[UnitColumns.VISIBILITY.value] / nu
    units[UnitColumns.SLEEVES.value] = unit_of_sleeve.groupby(unit_of_sleeve, sort=False).size()
    units.index.name = 'unit'
    return units


def style_axis(ax: plt.Axes,
               grid_axis: str = 'x'
               ) -> None:
    """Axis furniture of the manuscript exhibits: no top or right spine, light grid behind the data."""
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.grid(axis=grid_axis, color='0.9', lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9)


def plot_premia_with_bands(table: pd.DataFrame,
                           forecast: str = SURVEY_FORECAST
                           ) -> plt.Figure:
    """Implied premium over factor volatility with its band, and the calibrated premium as a marker."""
    volatility = table['factor_volatility']
    implied = table[f"{forecast}_implied"] / volatility
    lower = table[f"{forecast}_lower"] / volatility
    upper = table[f"{forecast}_upper"] / volatility
    calibrated = table['calibrated_premium'] / volatility
    positions = np.arange(len(table.index))[::-1]  # first factor on top

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.axvline(0.0, color=GRAY, lw=0.8, zorder=1)
    ax.errorbar(implied, positions, xerr=[implied - lower, upper - implied], fmt='o', color=BLUE,
                elinewidth=1.6, capsize=3, markersize=5, zorder=3,
                label=f"{forecast}: implied premium with {CONFIDENCE_LEVEL:.0%} band")
    ax.scatter(calibrated, positions, marker='D', s=34, color=ORANGE, zorder=4,
               label=f"{REFERENCE_FORECAST}: calibrated premium")
    # premium and band in percent per annum, at the right of each row
    ax.text(1.02, len(positions) - 0.3, f"Implied premium, % p.a. [{CONFIDENCE_LEVEL:.0%} band]",
            transform=ax.get_yaxis_transform(), va='center', fontsize=8, color=GRAY)
    for position, factor in zip(positions, table.index):
        row = 1e2 * table.loc[factor, [f"{forecast}_implied", f"{forecast}_lower", f"{forecast}_upper"]]
        ax.text(1.02, position, f"{row.iloc[0]:.2f} [{row.iloc[1]:.2f}, {row.iloc[2]:.2f}]",
                transform=ax.get_yaxis_transform(), va='center', fontsize=8)
    ax.set_yticks(positions)
    ax.set_yticklabels(table.index)
    ax.set_ylim(-0.6, len(positions) - 0.4)
    ax.set_xlabel('Premium over factor volatility', fontsize=9)
    ax.set_title(f"Factor premia implied by the {forecast.lower()} CMAs under the MATF risk model",
                 loc='left', fontsize=10)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8)
    style_axis(ax=ax)
    return fig


def plot_sleeve_residuals(units: pd.DataFrame,
                          forecast: str = SURVEY_FORECAST
                          ) -> plt.Figure:
    """Left: excess CMA against its fitted part. Right: observed against expected share of the residual score."""
    labels = [unit if count == 1 else f"{unit} ({count} sleeves)"
              for unit, count in units[UnitColumns.SLEEVES.value].items()]
    positions = np.arange(len(units.index))[::-1]  # first unit on top
    excess_cma = 1e2 * units[UnitColumns.EXCESS_CMA.value]
    fitted = 1e2 * units[UnitColumns.FITTED.value]
    residual_bp = 1e4 * units[UnitColumns.RESIDUAL.value]

    fig, (ax_cma, ax_share) = plt.subplots(1, 2, figsize=(11.0, 5.6), sharey=True,
                                           gridspec_kw={'width_ratios': [1.3, 1.0], 'wspace': 0.08})
    ax_cma.barh(positions, fitted, height=0.6, color=BLUE, zorder=2, label='Fitted by the implied premia')
    ax_cma.scatter(excess_cma, positions, marker='D', s=30, color=ORANGE, zorder=3, label='Excess CMA')
    label_x = np.maximum(excess_cma, fitted).to_numpy()
    for position, x, value in zip(positions, label_x, residual_bp):
        rounded = int(round(value))
        ax_cma.annotate('0 bp' if rounded == 0 else f"{rounded:+d} bp", xy=(x, position), xytext=(6, 0),
                        textcoords='offset points', va='center', fontsize=8, color=GRAY)
    ax_cma.set_xlim(right=1.12 * label_x.max())
    ax_cma.set_yticks(positions)
    ax_cma.set_yticklabels(labels)
    ax_cma.set_xlabel('% p.a. (residual in basis points beside each row)', fontsize=9)
    ax_cma.set_title('Excess CMA and its fitted part', loc='left', fontsize=10)
    ax_cma.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8)

    ax_share.barh(positions, 1e2 * units[UnitColumns.RESIDUAL_SHARE.value], height=0.6, color=BLUE, zorder=2,
                  label='Observed share')
    ax_share.scatter(1e2 * units[UnitColumns.EXPECTED_SHARE.value], positions, marker='|', s=170, linewidths=2.0,
                     color=ORANGE, zorder=3, label='Expected share (visibility / residual dimension)')
    ax_share.set_xlabel('% of the residual score', fontsize=9)
    ax_share.set_title('Share of the residual score', loc='left', fontsize=10)
    ax_share.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8)
    for ax in (ax_cma, ax_share):
        style_axis(ax=ax)
    fig.suptitle(f"{forecast} CMAs: what the implied MATF premia fit and what they leave", x=0.02, ha='left',
                 fontsize=11)
    return fig


def save_figure(fig: plt.Figure,
                file_path: Path
                ) -> None:
    fig.savefig(file_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def run_local(local: Locals,
              data_dir: Path = DATA_DIR,
              output_dir: Optional[Path] = None  # None writes to the working directory
              ) -> None:
    inputs = load_public_inputs(data_dir=data_dir)
    output_dir = Path.cwd() if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if local == Locals.PREMIA_TABLE:
        build_premia_table(inputs=inputs).to_csv(output_dir / 'consensus_premia_with_bands.csv', index_label='factor')
        build_sharpe_table(inputs=inputs).to_csv(output_dir / 'consensus_sharpe_accounting.csv', index_label='forecast')

    elif local == Locals.PREMIA_CHART:
        fig = plot_premia_with_bands(table=build_premia_table(inputs=inputs))
        save_figure(fig=fig, file_path=output_dir / 'consensus_premia_with_bands.png')

    elif local == Locals.SLEEVE_RESIDUALS:
        units = build_reportable_units(inputs=inputs)
        units.to_csv(output_dir / 'consensus_sleeve_residuals.csv')
        fig = plot_sleeve_residuals(units=units)
        save_figure(fig=fig, file_path=output_dir / 'consensus_sleeve_residuals.png')

    else:
        raise ValueError(f"unknown local, got {local!r}")


if __name__ == '__main__':
    for local_ in Locals:
        run_local(local=local_)
