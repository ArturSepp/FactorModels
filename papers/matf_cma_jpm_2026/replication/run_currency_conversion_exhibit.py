"""
Exhibit S10 and the quoted numbers of Section D of the online supplement: currency conversion
of the non-USD equity sleeves and of a hedged share class.

The calibration prices every equity sleeve from one parent forecast mu_c in the parent's own
currency c through the monthly payoff R = g + (1 - zeta) xi + zeta psi + g xi, so that
    xi_bar     = -(1 - omega) (r_c - r_ref) / 12          expected monthly appreciation of c
    psi        = (1 + r_ref / 12) / (1 + r_c / 12) - 1     one-month forward premium
    mu         = mu_c + 12 (1 - zeta) xi_bar + 12 zeta psi + 12 E[g xi]
    12 E[g xi] = 12 Cov(g, xi) + mu_c xi_bar
with omega the retained share of the cash differential and zeta the hedge ratio on opening
principal. The pricing loadings are (1 + xi_bar) times the loadings of the parent fit.

This module reads the stored conversion terms of the calibration, typesets them and derives the
numbers that Section D quotes. It estimates nothing: no loading, covariance or forecast is refitted.
  EXHIBIT_ROWS  exhibit_currency_conversion_usd.tex  Panel A, USD book, four non-USD sleeves
                exhibit_currency_conversion_chf.tex  Panel B, CHF book, MSCI USA and its class
                                                     hedged to CHF
  TEXT_CLAIMS   currency_conversion_claims.json      poles of omega, the Balanced effect, the
                                                     window range, the hedged spread and, where
                                                     the pricing loadings are present, the checks
                                                     against them and the comparison of the two
                                                     loading routes
Input: data/public/currency_conversion_2026.csv, one row per exhibit row. The pricing loadings of
the four non-USD sleeves are not distributed; without them TEXT_CLAIMS skips the last group of
numbers with a message.
Units: the input file holds annual decimals, and the covariance is in monthly decimal units.
Fragments print percent per annum, and the claims file names the unit in every key.
Entry point: run_local(local=...) under __main__. MATF_CMA_OUTPUT redirects fragments and claims.
Does not belong here: the conversion of the calibration itself, and any refit.
"""
# packages
import argparse
import json
import os
import pandas as pd
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List
# project
from local_path import get_snapshot_path, load_cma_data

PRIVATE_SNAPSHOT = '2026_matf_cma_model_q3_pe060_20261029'  # the paper calibration with the pricing loadings
INPUT_FILE = Path(__file__).resolve().parent / 'data' / 'public' / 'currency_conversion_2026.csv'
OUTPUT_DIR = (Path(os.environ['MATF_CMA_OUTPUT']) if os.environ.get('MATF_CMA_OUTPUT')
              else Path(__file__).resolve().parent / 'figures')
# rows of the exhibit: ticker -> printed label
PANEL_A_SLEEVES: Dict[str, str] = {'NDDLUK Index': 'UK', 'MSDEXKSN Index': 'Europe ex-UK',
                                   'NDDLJN Index': 'Japan', 'NDDLSZ Index': 'Switzerland'}
PANEL_B_VARIANTS: Dict[str, str] = {'NDDUUS Index': 'MSCI USA, unhedged',
                                    'M0USHCHF Index': 'MSCI USA, hedged to CHF'}
PANEL_ROWS: Dict[str, Dict[str, str]] = {'USD': PANEL_A_SLEEVES, 'CHF': PANEL_B_VARIANTS}
MANDATE = 'Balanced with Alts'
TOLERANCE = 1e-10  # annual decimals; the stored terms are exact to floating point
READ_EXACT = dict(index_col=0, float_precision='round_trip')


class Locals(Enum):
    EXHIBIT_ROWS = 1
    TEXT_CLAIMS = 2


class InputColumns(str, Enum):
    """Columns of the input file, indexed by ticker; annual decimals unless stated."""
    REFERENCE = 'reference'  # reference currency of the book
    CURRENCY = 'currency'  # currency c of the parent
    PARENT = 'parent'  # ticker of the parent index
    PARENT_BOOK = 'parent_book'  # reference currency of the book that supplies the parent forecast
    HEDGE_RATIO = 'hedge_ratio'  # zeta
    PARENT_CMA = 'parent_cma'  # mu_c, total CMA of the parent in its own currency
    LOCAL_CASH = 'local_cash'  # r_c, cash anchor of the parent currency
    REFERENCE_CASH = 'reference_cash'  # r_ref, cash anchor of the reference currency
    RETAINED_SHARE = 'retained_share'  # omega
    COVARIANCE = 'monthly_covariance'  # Cov(g, xi), monthly decimal units
    COVARIANCE_SPAN = 'covariance_span_months'  # span of the exponentially weighted covariance, months
    OBSERVATIONS = 'observations'  # matched months of the covariance
    MULTIPLIER = 'mean_multiplier'  # 1 + xi_bar, the scale of the pricing loadings
    SPOT = 'spot'  # 12 (1 - zeta) xi_bar
    CARRY = 'carry'  # 12 zeta psi
    INTERACTION = 'interaction'  # 12 E[g xi]
    TOTAL_CMA = 'total_cma'  # mu, total CMA in the reference currency
    WINDOW_SENSITIVITY = 'window_sensitivity'  # total CMA under a full-history covariance less total_cma


class PanelColumns(str, Enum):
    """Columns of the exhibit panels, annual decimals unless stated."""
    LABEL = 'label'
    CURRENCY = 'currency'
    LOCAL_CASH = 'local_cash'
    PARENT_CMA = 'parent_cma'
    DIFFERENTIAL = 'differential'  # reference cash less local cash
    HEDGE_RATIO = 'hedge_ratio'
    SPOT = 'spot'
    CARRY = 'carry'
    INTERACTION = 'interaction'  # 12 E[g xi]
    COVARIANCE_TERM = 'covariance_term'  # 12 Cov(g, xi)
    MEAN_TERM = 'mean_term'  # mu_c xi_bar
    TOTAL_CMA = 'total_cma'
    WINDOW_SENSITIVITY = 'window_sensitivity'  # full-history less span covariance


@dataclass(frozen=True)
class ConversionInputs:
    """Stored conversion terms of the exhibit rows, one frame per reference book."""
    books: Dict[str, pd.DataFrame]  # reference currency -> rows of the input file
    cash: pd.Series  # cash anchor per currency, annual decimal
    retained_share: float  # omega
    covariance_span_months: float

    def __post_init__(self):
        required = [column.value for column in InputColumns]
        for reference, rows in PANEL_ROWS.items():
            if reference not in self.books:
                raise ValueError(f"the inputs hold no {reference} book, got {list(self.books)!r}")
            frame = self.books[reference]
            missing = [name for name in required if name not in frame.columns] + [t for t in rows if t not in frame.index]
            if missing:
                raise ValueError(f"the {reference} book misses {missing!r}")
            if not (frame.loc[list(rows), InputColumns.REFERENCE.value] == reference).all():
                raise ValueError(f"the rows of the {reference} book are not priced in {reference}")
        if not 0.0 <= self.retained_share <= 1.0:
            raise ValueError(f"retained share must be in [0, 1], got {self.retained_share!r}")


def load_conversion_inputs(input_file: Path = INPUT_FILE) -> ConversionInputs:
    """The stored conversion terms of both books, the cash anchors and omega."""
    if not Path(input_file).is_file():
        raise ValueError(f"conversion inputs not found, got {str(input_file)!r}")
    rows = pd.read_csv(input_file, **READ_EXACT)
    missing = [column.value for column in InputColumns if column.value not in rows.columns]
    if missing:
        raise ValueError(f"{Path(input_file).name} misses the columns {missing!r}")
    cash: Dict[str, float] = {}
    for currency_column, cash_column in ((InputColumns.CURRENCY, InputColumns.LOCAL_CASH),
                                         (InputColumns.REFERENCE, InputColumns.REFERENCE_CASH)):
        for currency, rate in zip(rows[currency_column.value], rows[cash_column.value]):
            if cash.setdefault(currency, float(rate)) != float(rate):
                raise ValueError(f"two cash anchors for {currency}, got {cash[currency]!r} and {float(rate)!r}")
    constants: Dict[str, float] = {}
    for column in (InputColumns.RETAINED_SHARE, InputColumns.COVARIANCE_SPAN):
        values = rows[column.value].unique()
        if len(values) != 1:
            raise ValueError(f"{column.value} must hold one value for all rows, got {list(values)!r}")
        constants[column.value] = float(values[0])
    books = {reference: rows.loc[rows[InputColumns.REFERENCE.value] == reference] for reference in PANEL_ROWS}
    return ConversionInputs(books=books,
                            cash=pd.Series(cash, dtype=float),
                            retained_share=constants[InputColumns.RETAINED_SHARE.value],
                            covariance_span_months=constants[InputColumns.COVARIANCE_SPAN.value])


# The conversion code of the calibration is not distributed. build_panel checks this closed form
# against the stored terms.
def convert_forecast(parent_cma: float,
                     local_cash: float,  # annual decimal, cash anchor of the parent currency
                     reference_cash: float,  # annual decimal, cash anchor of the reference currency
                     monthly_covariance: float,  # Cov(g, xi) in monthly decimal units
                     hedge_ratio: float,  # zeta
                     retained_share: float  # omega
                     ) -> pd.Series:
    """The four terms of the conversion and their total, annual decimals."""
    if not 0.0 <= hedge_ratio <= 1.0 or not 0.0 <= retained_share <= 1.0:
        raise ValueError(f"hedge ratio and retained share must be in [0, 1], got {hedge_ratio!r}, {retained_share!r}")
    appreciation = -(1.0 - retained_share) * (local_cash - reference_cash) / 12.0
    forward_premium = (1.0 + reference_cash / 12.0) / (1.0 + local_cash / 12.0) - 1.0
    terms = {PanelColumns.SPOT.value: 12.0 * (1.0 - hedge_ratio) * appreciation,
             PanelColumns.CARRY.value: 12.0 * hedge_ratio * forward_premium,
             PanelColumns.COVARIANCE_TERM.value: 12.0 * monthly_covariance,
             PanelColumns.MEAN_TERM.value: parent_cma * appreciation}
    terms[PanelColumns.INTERACTION.value] = terms[PanelColumns.COVARIANCE_TERM.value] + terms[PanelColumns.MEAN_TERM.value]
    terms[PanelColumns.TOTAL_CMA.value] = (parent_cma + terms[PanelColumns.SPOT.value] + terms[PanelColumns.CARRY.value]
                                           + terms[PanelColumns.INTERACTION.value])
    return pd.Series(terms)


def build_panel(inputs: ConversionInputs,
                reference: str = 'USD'
                ) -> pd.DataFrame:
    """One exhibit panel from the stored terms, checked against the closed form."""
    if reference not in PANEL_ROWS:
        raise ValueError(f"unknown reference book, got {reference!r}; choose from {list(PANEL_ROWS)}")
    stored = inputs.books[reference]
    rows: Dict[str, pd.Series] = {}
    for ticker, label in PANEL_ROWS[reference].items():
        sheet = stored.loc[ticker]
        currency = sheet[InputColumns.CURRENCY.value]
        local_cash, reference_cash = float(inputs.cash[currency]), float(inputs.cash[reference])
        row = pd.Series({PanelColumns.LABEL.value: label,
                         PanelColumns.CURRENCY.value: currency,
                         PanelColumns.LOCAL_CASH.value: local_cash,
                         PanelColumns.PARENT_CMA.value: float(sheet[InputColumns.PARENT_CMA.value]),
                         PanelColumns.DIFFERENTIAL.value: reference_cash - local_cash,
                         PanelColumns.HEDGE_RATIO.value: float(sheet[InputColumns.HEDGE_RATIO.value]),
                         PanelColumns.SPOT.value: float(sheet[InputColumns.SPOT.value]),
                         PanelColumns.CARRY.value: float(sheet[InputColumns.CARRY.value]),
                         PanelColumns.INTERACTION.value: float(sheet[InputColumns.INTERACTION.value]),
                         PanelColumns.TOTAL_CMA.value: float(sheet[InputColumns.TOTAL_CMA.value]),
                         PanelColumns.WINDOW_SENSITIVITY.value: float(sheet[InputColumns.WINDOW_SENSITIVITY.value])})
        rebuilt = convert_forecast(parent_cma=row[PanelColumns.PARENT_CMA.value],
                                   local_cash=local_cash,
                                   reference_cash=reference_cash,
                                   monthly_covariance=float(sheet[InputColumns.COVARIANCE.value]),
                                   hedge_ratio=row[PanelColumns.HEDGE_RATIO.value],
                                   retained_share=inputs.retained_share)
        for name in (PanelColumns.SPOT, PanelColumns.CARRY, PanelColumns.INTERACTION, PanelColumns.TOTAL_CMA):
            if abs(rebuilt[name.value] - row[name.value]) > TOLERANCE:
                raise ValueError(f"{ticker} in the {reference} book: stored {name.value} {row[name.value]!r} "
                                 f"differs from the closed form {rebuilt[name.value]!r}")
        row[PanelColumns.COVARIANCE_TERM.value] = rebuilt[PanelColumns.COVARIANCE_TERM.value]
        row[PanelColumns.MEAN_TERM.value] = rebuilt[PanelColumns.MEAN_TERM.value]
        rows[ticker] = row
    return pd.DataFrame(rows).T


def convert_at_retained_share(inputs: ConversionInputs,
                              retained_share: float
                              ) -> pd.Series:
    """USD total CMAs of the Panel A sleeves at another retained share, other inputs as stored."""
    stored = inputs.books['USD']
    totals = {}
    for ticker in PANEL_A_SLEEVES:
        sheet = stored.loc[ticker]
        totals[ticker] = convert_forecast(parent_cma=float(sheet[InputColumns.PARENT_CMA.value]),
                                          local_cash=float(inputs.cash[sheet[InputColumns.CURRENCY.value]]),
                                          reference_cash=float(inputs.cash['USD']),
                                          monthly_covariance=float(sheet[InputColumns.COVARIANCE.value]),
                                          hedge_ratio=0.0,
                                          retained_share=retained_share)[PanelColumns.TOTAL_CMA.value]
    return pd.Series(totals)


def check_against_snapshot(inputs: ConversionInputs) -> Dict[str, float]:
    """Tie Panel A to the paper calibration, and compare the risk loadings and the two routes to the pricing loadings."""
    cma = load_cma_data()
    snapshot_path = get_snapshot_path(PRIVATE_SNAPSHOT)
    cma.verify_manifest(snapshot_path=snapshot_path)
    tickers = list(PANEL_A_SLEEVES)
    panel = build_panel(inputs=inputs, reference='USD')
    assets = pd.read_csv(snapshot_path / 'assets.csv', **READ_EXACT).loc[tickers]
    if (assets['base_total_cma'] - panel[PanelColumns.TOTAL_CMA.value].astype(float)).abs().max() > TOLERANCE:
        raise ValueError('Panel A totals differ from the base total CMAs of the paper calibration')
    # currency-conversion adjustment: omega (r_c - r_ref) + 12 Cov + r_c xi_bar for an unhedged sleeve
    appreciation = -(1.0 - inputs.retained_share) * (-panel[PanelColumns.DIFFERENTIAL.value].astype(float)) / 12.0
    cash_term = panel[PanelColumns.LOCAL_CASH.value].astype(float) * appreciation
    adjustment = (-inputs.retained_share * panel[PanelColumns.DIFFERENTIAL.value].astype(float)
                  + panel[PanelColumns.COVARIANCE_TERM.value].astype(float) + cash_term)
    if (adjustment - assets['fx_shift']).abs().max() > TOLERANCE:
        raise ValueError('the currency-conversion adjustment differs from fx_shift of the paper calibration')
    components = assets['equity_regional_addon'] + assets['native_pricing_adjustment'] + assets['fx_shift']
    if (components - assets['model_mean_adjustment']).abs().max() > TOLERANCE:
        raise ValueError('the three components of b do not add to model_mean_adjustment')
    # two routes to the pricing loadings: the own-currency book and the hedged fit of the USD book
    premia = pd.read_csv(snapshot_path / 'factor_premia.csv', **READ_EXACT)['base']
    pricing = pd.read_csv(snapshot_path / 'pricing_betas.csv', **READ_EXACT).loc[tickers, premia.index]
    hedged = pd.read_csv(snapshot_path / 'native_mean_betas.csv', **READ_EXACT).loc[tickers, premia.index]
    risk = pd.read_csv(snapshot_path / 'betas.csv', **READ_EXACT).loc[tickers, premia.index]
    premium_gap = (risk - pricing) @ premia  # factor premium of the risk loadings less the pricing loadings
    if (premium_gap + assets['native_pricing_adjustment']).abs().max() > TOLERANCE:
        raise ValueError('the loading difference differs from native_pricing_adjustment of the paper calibration')
    stored = inputs.books['USD'].loc[tickers]
    gap = pricing - hedged.mul(stored[InputColumns.MULTIPLIER.value], axis=0)
    own_book = stored[InputColumns.PARENT_BOOK.value] != 'USD'
    if gap.loc[~own_book].abs().max().max() > 1e-8:
        raise ValueError('a sleeve without its own book must price from the hedged fit of the USD book')
    implied = gap.loc[own_book] @ premia
    slugs = {ticker: label.lower().replace(' ', '_').replace('-', '_') for ticker, label in PANEL_A_SLEEVES.items()}
    claims = {f"currency_adjustment_{slug}_pp": 100.0 * assets.at[ticker, 'fx_shift'] for ticker, slug in slugs.items()}
    claims.update({f"risk_less_pricing_premium_{slug}_pp": 100.0 * premium_gap[ticker] for ticker, slug in slugs.items()})
    claims.update(cash_cross_term_max_bp=1e4 * cash_term.abs().max(),
                  route_sleeves_with_own_book=float(own_book.sum()),
                  route_gap_max_abs_loading=float(gap.loc[own_book].abs().max().max()),
                  route_gap_min_abs_implied_bp=1e4 * float(implied.abs().min()),
                  route_gap_max_abs_implied_bp=1e4 * float(implied.abs().max()))
    return claims


def build_text_claims(inputs: ConversionInputs) -> Dict[str, float]:
    """The numbers Section D quotes beside the exhibit, one unit per key."""
    cma = load_cma_data()
    panel_a = build_panel(inputs=inputs, reference='USD')
    panel_b = build_panel(inputs=inputs, reference='CHF')
    base = convert_at_retained_share(inputs=inputs, retained_share=inputs.retained_share)
    if (base - panel_a[PanelColumns.TOTAL_CMA.value].astype(float)).abs().max() > TOLERANCE:
        raise ValueError('conversion at the stored retained share must reproduce Panel A')
    full_parity = convert_at_retained_share(inputs=inputs, retained_share=0.0)
    random_walk = convert_at_retained_share(inputs=inputs, retained_share=1.0)
    weights = cma.get_benchmark_weights(mandate=MANDATE).reindex(base.index)
    if weights.isna().any():
        raise ValueError(f"benchmark {MANDATE!r} misses a Panel A sleeve, got {weights.to_dict()!r}")
    sensitivity = panel_a[PanelColumns.WINDOW_SENSITIVITY.value].astype(float)
    unhedged, hedged = (panel_b.loc[ticker] for ticker in PANEL_B_VARIANTS)
    claims = dict(retained_share=inputs.retained_share,
                  covariance_span_months=inputs.covariance_span_months,
                  swiss_cma_full_parity_pct=100.0 * full_parity['NDDLSZ Index'],
                  swiss_cma_base_pct=100.0 * base['NDDLSZ Index'],
                  swiss_cma_random_walk_pct=100.0 * random_walk['NDDLSZ Index'],
                  balanced_weight_four_sleeves_pct=100.0 * weights.sum(),
                  balanced_effect_full_parity_bp=1e4 * float(weights @ (full_parity - base)),
                  balanced_effect_random_walk_bp=1e4 * float(weights @ (random_walk - base)),
                  window_sensitivity_min_pp=100.0 * sensitivity.min(),
                  window_sensitivity_max_pp=100.0 * sensitivity.max(),
                  mean_term_max_abs_panel_a_bp=1e4 * panel_a[PanelColumns.MEAN_TERM.value].astype(float).abs().max(),
                  panel_b_parent_cma_pct=100.0 * float(unhedged[PanelColumns.PARENT_CMA.value]),
                  panel_b_differential_pp=-100.0 * float(unhedged[PanelColumns.DIFFERENTIAL.value]),
                  panel_b_hedged_less_unhedged_pp=100.0 * float(hedged[PanelColumns.TOTAL_CMA.value]
                                                                 - unhedged[PanelColumns.TOTAL_CMA.value]))
    try:
        claims.update(check_against_snapshot(inputs=inputs))
    except FileNotFoundError:
        print('The pricing loadings of the four non-USD sleeves are not distributed; the checks against the '
              'paper calibration and the comparison of the two loading routes are skipped.')
    return claims


def signed(value: float, digits: int = 2) -> str:
    """Math-mode signed percent, zero without a sign."""
    text = f"{100.0 * value:+.{digits}f}"
    return f"${float(text):.{digits}f}$" if float(text) == 0.0 else f"${text}$"


def write_rows(rows: List[str],
               header: List[str],
               file_name: str,
               output_dir: Path
               ) -> Path:
    """Write one row fragment with its provenance header, CRLF line ends as the other fragments."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / file_name
    path.write_bytes('\r\n'.join(header + rows + ['']).encode('utf-8'))
    return path


def run_local(local: Locals,
              input_file: Path = INPUT_FILE,
              output_dir: Path = OUTPUT_DIR
              ) -> None:
    source = f"% Source: replication/run_currency_conversion_exhibit.py on data/public/{Path(input_file).name}."

    if local == Locals.EXHIBIT_ROWS:
        inputs = load_conversion_inputs(input_file=input_file)
        panel_a = build_panel(inputs=inputs, reference='USD')
        rows = [f"\t\t\t{row[PanelColumns.LABEL.value]} & {row[PanelColumns.CURRENCY.value]}"
                f" & {100.0 * row[PanelColumns.LOCAL_CASH.value]:.2f} & {100.0 * row[PanelColumns.PARENT_CMA.value]:.2f}"
                f" & {100.0 * row[PanelColumns.DIFFERENTIAL.value]:.2f} & {signed(row[PanelColumns.SPOT.value])}"
                f" & {signed(row[PanelColumns.INTERACTION.value])} & {100.0 * row[PanelColumns.TOTAL_CMA.value]:.2f}"
                f" & {signed(row[PanelColumns.WINDOW_SENSITIVITY.value])} \\\\"
                for _, row in panel_a.iterrows()]
        header = ['% ===== tab:currency_conversion rows, Panel A =====', source,
                  '% Columns: sleeve, currency, cash anchor, native CMA, differential, spot, interaction, USD CMA, '
                  'full-history sensitivity (all % p.a.).']
        write_rows(rows=rows, header=header, file_name='exhibit_currency_conversion_usd.tex', output_dir=output_dir)
        panel_b = build_panel(inputs=inputs, reference='CHF')
        rows = [f"\t\t\t{row[PanelColumns.LABEL.value]} & {row[PanelColumns.HEDGE_RATIO.value]:.0f}"
                f" & {signed(row[PanelColumns.SPOT.value])} & {signed(row[PanelColumns.CARRY.value])}"
                f" & {signed(row[PanelColumns.INTERACTION.value])} & {100.0 * row[PanelColumns.TOTAL_CMA.value]:.2f} \\\\"
                for _, row in panel_b.iterrows()]
        header = ['% ===== tab:currency_conversion rows, Panel B =====', source,
                  '% Columns: variant, hedge ratio, spot, carry, interaction, CHF CMA (all % p.a.).']
        write_rows(rows=rows, header=header, file_name='exhibit_currency_conversion_chf.tex', output_dir=output_dir)
        print(pd.concat([panel_a, panel_b]).to_string())

    elif local == Locals.TEXT_CLAIMS:
        claims = build_text_claims(inputs=load_conversion_inputs(input_file=input_file))
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / 'currency_conversion_claims.json').write_text(json.dumps(claims, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(claims, indent=2))

    else:
        raise ValueError(f"unknown local, got {local!r}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Exhibit S10 and the quoted numbers of Section D of the online supplement.')
    parser.add_argument('--inputs', type=Path, default=INPUT_FILE,
                        help='input file of the stored conversion terms')
    args = parser.parse_args()
    for local_ in (Locals.EXHIBIT_ROWS, Locals.TEXT_CLAIMS):
        run_local(local=local_, input_file=args.inputs)
