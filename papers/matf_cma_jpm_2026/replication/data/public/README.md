# Public snapshot of the 2026 MATF-CMA calibration

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-30](https://github.com/ArturSepp/FactorModels/commit/975c593dd59c59cbf77494c4dbb45b0fbc1e4ab2)*

[FactorModels](https://github.com/ArturSepp/FactorModels) · [Software citation](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff)

The files of this folder are released under the MIT License of the repository, the same terms as the code ([LICENSE](../../../../../LICENSE)). The survey lines of `consensus_survey_lines.csv` are quoted from the survey named below.

The folder `matf_cma_2026/` holds the frozen model inputs of the 2026 MATF-CMA calibration, valued 30 September 2026, for the 18 sleeves and 11 factors of the paper. All values are annual arithmetic decimals in USD. Every value equals the calibration of the paper; nothing was rounded or recomputed.

| File | Content |
|---|---|
| `assets.csv` | Per sleeve, indexed by ticker: sleeve name, asset class, historical alpha, residual and total volatility, R², cash rate, admission weight, excess CMA before alpha, non-alpha mean adjustment, and the stress and upside total CMAs and excess changes |
| `betas.csv` | Loadings of the 18 sleeves on the 11 factors |
| `factor_covar.csv` | Covariance of the 11 factors |
| `factor_premia.csv` | Calibrated factor premia, base, stress and upside |
| `factor_premium_component_inputs.json` | Current and long-run components of the fundamental premia, and the monthly volatility of each factor |
| `consensus_survey_lines.csv` | The 13 survey lines mapped to the sleeves, 10-year arithmetic average |
| `MANIFEST.json` | Valuation date, currency, units, the model parameters the exhibits read, the survey source, and the SHA-256 of every file |

## Loading

Load the folder with the shared loader of `papers/cma_data`, which verifies every file against `MANIFEST.json` and fails on any change:

```python
from pathlib import Path
from matf.inputs import load_cma_data

inputs = load_cma_data().load_snapshot(tag='matf_cma_2026', snapshots_path=Path('data/public'))
```

The return panels and the factor histories are licensed and not part of the snapshot. The loader sets them to `None`, and `inputs.require_panel(...)` raises a message naming the missing input.

## The two public forecasts

- `MATF` is the excess CMA of each sleeve, `factor_excess_cma + w_paper * alpha`. It includes the admitted alpha.
- `Consensus` is the 10-year arithmetic average of the sleeve's survey line less the cash rate. The source is the August 2026 survey of capital market assumptions of Horizon Actuarial Services, Exhibit 17, 43 advisors. The mapping of sleeves to survey lines is `HORIZON_MAP` in `papers/cma_data/consensus.py`.

One survey line covers the four developed ex-US equity sleeves, and one covers the two emerging equity sleeves. A result per sleeve is an artefact of the mapping for these six sleeves, so the decomposition reports each group as one unit. Insurance-Linked has no survey line and is left out of the decomposition.

## Reproduce the forecast comparison

From the replication directory, run `python run_replication.py --only 2,S1,S2 --output ../../../../matf-gls`.
The common set has 17 sleeves. It supplies the implied premia, residual visibility, interval
half-widths and the two public series in the interval plot. See the [exhibit guide](../../README.md).

The snapshot holds no forecast of Providers A to D, no return panel and no factor history. The rows of Providers A to D, the bootstrap exhibit and the factor histories need those licensed inputs.

## Currency conversion inputs of Exhibit S10

`currency_conversion_2026.csv` holds the stored conversion terms of the same calibration for the six rows of Exhibit S10 of the Online Supplement: the four non-USD equity sleeves in the USD book, and MSCI USA with its share class hedged to CHF in the CHF book. `matf/currency.py` reads it. Values are annual decimals, and `monthly_covariance` is in monthly decimal units. Every value equals the calibration of the paper; nothing was rounded or recomputed.

| Column | Content |
|---|---|
| `ticker` | Row of the exhibit |
| `reference`, `currency` | Reference currency of the book, and the currency of the parent index |
| `parent`, `parent_book` | Ticker of the parent index, and the reference currency of the book that supplies its forecast |
| `hedge_ratio` | Share of opening principal hedged, 0 or 1 |
| `parent_cma` | Total CMA of the parent in its own currency |
| `local_cash`, `reference_cash` | Cash anchors of the two currencies |
| `retained_share` | Share of the cash differential that the unhedged investor retains |
| `monthly_covariance`, `covariance_span_months`, `observations` | Covariance of the parent return with the currency return, its span and the matched months |
| `mean_multiplier` | One plus the expected monthly appreciation, the scale of the pricing loadings |
| `spot`, `carry`, `interaction` | The three conversion terms |
| `total_cma` | Total CMA in the reference currency |
| `window_sensitivity` | Total CMA under a full-history covariance less `total_cma` |

The pricing loadings of the four non-USD sleeves are not part of the public files.
