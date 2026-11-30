# Public snapshot of the 2026 MATF-CMA calibration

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
inputs = cma_data.load_snapshot(tag='matf_cma_2026', snapshots_path=Path('data/public'))
```

The return panels and the factor histories are licensed and not part of the snapshot. The loader sets them to `None`, and `inputs.require_panel(...)` raises a message naming the missing input.

## The two forecasts of the example

- `MATF` is the excess CMA of each sleeve, `factor_excess_cma + w_paper * alpha`. It includes the admitted alpha.
- `Consensus` is the 10-year arithmetic average of the sleeve's survey line less the cash rate. The source is the August 2026 survey of capital market assumptions of Horizon Actuarial Services, Exhibit 17, 43 advisors. The mapping of sleeves to survey lines is `HORIZON_MAP` in `papers/cma_data/consensus.py`.

One survey line covers the four developed ex-US equity sleeves, and one covers the two emerging equity sleeves. A result per sleeve is an artefact of the mapping for these six sleeves, so the example reports each group as one unit. Insurance-Linked has no survey line and is left out of the decomposition.

## What the example reproduces

`run_consensus_decomposition_example.py` reads this snapshot and calls `infer_factor_premia` and `compute_cma_diagnostics` of `factormodels`. It reproduces:

- the MATF and Consensus rows of Exhibit 2 of the article,
- the MATF and Consensus rows of Exhibit S2 of the Online Supplement,
- the visibility, expected-share and MATF columns of Exhibit S1 of the Online Supplement, through `build_reportable_units(inputs, forecast='MATF')`.

The implied premia and their 95% bands agree with the stored audit of the paper to 1e-16, and with the printed exhibits at their rounding.

The snapshot holds no forecast of Providers A to D, no return panel and no factor history. The rows of Providers A to D, the bootstrap exhibit and the factor histories need those licensed inputs.
