# Replicating MATF-CMA

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-30](https://github.com/ArturSepp/FactorModels/commit/975c593dd59c59cbf77494c4dbb45b0fbc1e4ab2)*

[FactorModels](https://github.com/ArturSepp/FactorModels) · [Software citation](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff)

**Capital Market Assumptions and Strategic Asset Allocation Using Multi-Asset Tradable Factors**

Artur Sepp, Emilie Hansen and Mika Kastenholz · [*The Journal of Portfolio Management*](https://www.pm-research.com/content/iijpormgmt/early/2026/12/24/jpm2026108), published online 24 December 2026 · [Online supplement on SSRN](https://ssrn.com/abstract=6785958)

How much does a forecast change an investable portfolio? For the Balanced with Alternatives mandate, Exhibit 1 reports **8.70%** expected annual USD total return under MATF and **8.12%** under Consensus. Each portfolio is evaluated under its own forecast. Applying the illustrative alpha budget and sleeve limits reduces the MATF estimate to **8.59%** in Exhibit 6. These are arithmetic forecasts as of 30 September 2026.

## Quick start

Use a checkout of [FactorModels](https://github.com/ArturSepp/FactorModels) so that the [shared loader](../../cma_data) is available. From the repository root, with an external Python 3.12 environment active, install the released dependencies and change into this folder.

```sh
python -m pip install factormodels==0.6.1 optimalportfolios==10.0.4 qis==6.1.1 factorlasso==1.1.0 cvxpy==1.9.4 clarabel==0.11.1 numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 statsmodels==0.15.0 matplotlib==3.11.2
cd papers/matf_cma_jpm_2026/replication
```

**One command runs and checks every available exhibit.** The example writes beside the checkout. Choose a new or empty directory outside the checkout for each run.

```sh
python run_replication.py --output ../../../../matf-results
```

A public run needs no settings file, market data connection or commercial solver. Expect **14 manuscript files**, including 12 LaTeX fragments and two graphics. The runner checks **1,137 cells in 12 reference tables**. Seven exhibits are complete, five have public subsets, three require licensed histories and four are typeset directly. Expected omissions are reported at startup. A failed input, computation or reference check returns a nonzero exit code.

| To reproduce | Command |
|---|---|
| List IDs, files and data requirements | `python run_replication.py --list` |
| All available charts | `python run_replication.py --only figures --output ../../../../matf-charts` |
| Forecast decomposition and interval panels | `python run_replication.py --only 2,S1,S2 --output ../../../../matf-gls` |
| Baseline versus budgeted policy | `python run_replication.py --only 1,6 --output ../../../../matf-policy` |

`--only figures` builds the waterfall (4) and conditional intervals (S2B) publicly. The policy precision plot (9) also runs in full mode. Explicitly requesting an unavailable ID fails with the missing requirement. The main results above were checked on Windows with Python 3.12.7. Warm public runs took 10–16 seconds on a 20-logical-processor Windows workstation. Imports and initial compilation can take longer.

## Where to find the results

| Location under the output directory | Contents |
|---|---|
| `figures/` | Only the selected LaTeX fragments and publication graphics, using the manuscript filenames |
| `tables/` | CSVs with panel, row, column and value, plus the observations and interval flags behind S2B |
| `checks/` | Maximum absolute errors, independent GLS checks, policy and text-claim diagnostics as applicable |
| `manifest.json` | Coverage by ID, missing inputs, versions, solver, SHA-256 hashes, run time and status |

For example, open `tables/ex06_budgeted_policy.csv` and select `panel=statistics` and `row=total_return`. The baseline and budgeted columns retain the original data keys `Production` and `Illustrative compliant`. The difference between 0.08698847 and 0.08585989 is about 11.3 basis points. Multiply annual decimals by 100 for percentages or by 10,000 for basis points. S4 preserves the formatted cells and blank small loadings of the printed table. The [snapshot](data/public/README.md) contains the unrounded inputs.

## Exhibit guide

Links in the last column point to the frozen public reference data. The runner produces the corresponding CSV from the computed panels. Full mode adds the licensed observations. Use `--list` for the exact manuscript filenames.

| Exhibit | Research question | Public replication | Code and reference |
|---|---|---|---|
| 1 | How does the forecast change the allocation? | Benchmark, MATF and Consensus. Providers A–D require a licence. | [Allocation](matf/providers.py) · [CSV](expected/ex01_provider_saa.csv) |
| 2 | Which premia are implied by the forecast? | MATF and Consensus on 17 sleeves | [Decomposition](matf/providers.py) · [CSV](expected/ex02_provider_decomposition.csv) |
| 3 | How do current and long-run premiums blend? | All 11 factors | [Factors](matf/factors.py) · [CSV](expected/ex03_factor_premia.csv) |
| 4 | What builds up each excess return? | Full waterfall | [Channels](matf/sleeves.py) · [CSV](expected/ex04_construction_waterfall.csv) |
| 5 | Which alpha admissions pass the caps? | All admitted sleeves and portfolio score | [Audit](matf/factors.py) · [CSV](expected/ex05_admission_audit.csv) |
| 6 | What changes under the budget? | Both policies and their allocations | [Policy](matf/policy.py) · [CSV](expected/ex06_budgeted_policy.csv) |
| 7 | Which exceptions are allowed? | Typeset in the article | No generated file |
| 8 | What are the 2022 and 2023 shocks? | Licensed factor net asset values (NAVs) required | [Scenarios](matf/factors.py) |
| 9 | How stable is the mandate policy? | Licensed sleeve returns and NAVs required | [Policy bootstrap](matf/policy_precision.py) |
| S1 | Where are residuals visible? | Visibility, expected shares and MATF. Provider B requires a licence. | [Diagnostics](matf/audit.py) · [CSV](expected/s1_residual_visibility.csv) |
| S2 | How precise are implied premia? | Both panels for MATF and Consensus | [Intervals](matf/audit.py) · [CSV](expected/s2_interval_half_widths.csv) |
| S3 | How are factors constructed? | Baskets, targets and anchors. Empirical Sharpe requires NAVs. | [Construction](matf/factors.py) · [CSV](expected/s3_factor_construction.csv) |
| S4 | What are the exposures and forecasts? | All 18 sleeves | [Loadings](matf/sleeves.py) · [CSV](expected/s4_loadings_and_cmas.csv) |
| S5–S7 | What are the credit and sign conventions? | Typeset in the supplement | No generated files |
| S8 | How have the factors performed? | Licensed NAVs required | [Performance](matf/factors.py) |
| S9 | What covariance enters allocation? | Volatilities on the diagonal and correlations below | [Risk](matf/factors.py) · [CSV](expected/s9_factor_correlations.csv) |
| S10 | How does currency conversion affect forecasts? | Both USD and CHF panels. The additional loading comparison needs private inputs. | [Conversion](matf/currency.py) · [CSV](expected/s10_currency_conversion.csv) |

## Inputs and interpretation

- **Calibration.** The [frozen model](data/public/README.md) contains fitted loadings, residual risks, factor premia, covariance and admission weights. The waterfall adds the risk-loading contribution, pricing adjustment and admitted alpha to obtain an excess forecast. Adding the cash anchor gives the total forecast. The 60-month exponentially weighted volatility in Exhibit 3 measures the pricing scale. S9 reports the stored risk covariance used for allocation.
- **Comparison.** The August 2026 Horizon Actuarial Services survey, Exhibit 17, supplies ten-year arithmetic averages across 43 advisors. The [mapping](../../cma_data/consensus.py) assigns 13 survey lines. Insurance-Linked has no line. Its MATF forecast is retained for allocation and excluded from the common 17-sleeve comparison. FactorModels computes generalized least squares (GLS) diagnostics. The 95% intervals in S2 are conditional on fitted exposures and the residual variance model. Four of 12 public intervals exclude the calibrated premium. In the full sample, nine of 36 intervals exclude it.
- **Mandates.** OptimalPortfolios maximises expected excess return with full investment, an annual tracking-error limit of 1.5% and sleeve weights between 50% and 150% of benchmark. The public solver is CLARABEL. The article used MOSEK. [Verification details](expected/README.md) explain tolerances and units. The public fragments with restricted columns are suitable for checking the released subset only.

## Licensed replication

For authorised users with the complete September calibration, install MOSEK (validated with version 11.2.3) and configure its licence. Pass the directory containing the verified `MANIFEST.json`, keeping its original name. The runner never searches local settings for a substitute.

```sh
python run_replication.py --mode full --snapshot "/path/to/2026_matf_cma_model_q3_pe060_20261029" --output ../../../../matf-full
```

The complete run produces 17 manuscript files. It adds providers A–D, the historical NAV panels, scenario shocks and all three charts. To run only the three charts, add `--only figures`. Exhibit 9 takes most of the time. Allow roughly 15–17 minutes per seed with five workers on the validation machine. [Paired quarterly samples](matf/bootstrap_common_horizon.py) preserve the common history, [estimators](matf/bootstrap_estimators.py) refit each draw and the [policy solver](matf/policy_precision.py) reoptimises eight mandates at fixed covariance. Each seed uses 20,000 draws with a mean block length of four quarters. Seed 42 supplies the chart, while 43 and 44 test stability. The plotted 5th to 95th percentiles describe sampling dispersion under the mandate. They do not predict realised returns. Set `--workers 1` for serial execution.

## Troubleshooting

- **Checksum failure** — restore the matching input and manifest from the same checkout. The runner never writes reference data.
- **Missing history or forecast** — use the public command for the released subset. Full mode validates the licensed files for the requested IDs.
- **Solver or verification failure** — inspect `manifest.json`, confirm the package versions and start a fresh output folder. No solver substitution is intended.
- **Developer checks** — with pytest installed, run `python -m pytest -q tests` from this directory. Historical snapshot tests skip when those separate licensed cuts are absent.
