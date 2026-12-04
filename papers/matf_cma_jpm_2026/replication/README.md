# Replication of the MATF-CMA paper

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Software: [FactorModels](https://github.com/ArturSepp/FactorModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff).

This folder recomputes the exhibits of the paper *Capital Market Assumptions and Strategic Asset Allocation Using Multi-Asset Tradable Factors* and its online supplement that depend only on the frozen model calibration. The calibration is valued 30 September 2026 and covers 18 sleeves and 11 multi-asset tradable factors (MATF) in USD. Its inputs ship as CSV files in [data/public](data/public/README.md). Every printed number of these exhibits equals the article and the supplement at their rounding.

## Two tiers

The code of every exhibit is here. The inputs come in two tiers.

- **Configuration tier.** The loadings, residual risk, factor covariance, factor premia, admission weights and capital market assumptions (CMAs) of the calibration, and the survey lines of the consensus forecast. These are the public snapshot `data/public/matf_cma_2026`, and every exhibit that needs only them runs from this folder. Exhibit S10 reads the stored conversion terms of `data/public/currency_conversion_2026.csv`.
- **Licensed tier.** The return histories of the 18 sleeves, the factor net asset values (NAVs) and the forecasts of Providers A to D are licensed and not distributed. The code that needs them is included. It stops with a message that names the missing input, and it never substitutes synthetic data.

## What is reproduced

| Exhibit | Content | Script | Tier |
|---|---|---|---|
| 1 | Optimal policy weights and statistics by provider | `run_provider_exhibits.py` | Benchmark, MATF and Consensus columns; A to D licensed |
| 2 | Factor premia implied by each provider's CMAs | `run_provider_exhibits.py` | MATF and Consensus rows; A to D licensed |
| 3 | Factor premia against their long-run anchors | `run_snapshot_tables.py` | configuration |
| 4 | Construction of each excess CMA from its channels | `run_universe_exhibits.py` | configuration |
| 5 | Admission audit of the alternative sleeves | `run_snapshot_tables.py` | configuration |
| 6 | Budgeted admission policy and its mandate | `run_compliant_policy.py` | configuration |
| 7 | Exceptions | set in the article | none |
| 8 | Scenario factor returns | `run_snapshot_tables.py` | licensed: factor NAVs |
| 9 | Bootstrap precision of optimized policy returns | `run_bootstrap_common_horizon.py`, `run_bootstrap_policy_precision.py` | licensed: return histories and factor NAVs |
| S1 | Residual visibility of each sleeve | `audit_current_gls.py`, `run_supplement_audit_exhibits.py` | visibility, expected share and MATF share; Provider B share licensed |
| S2 | Interval half-widths of the implied premia (Panel A), and the six implied premia of Exhibit 2 with their intervals against the calibrated premia (Panel B) | `audit_current_gls.py`, `run_supplement_audit_exhibits.py` | MATF and Consensus rows; A to D licensed |
| S3 | Factor construction | `run_snapshot_tables.py` | configuration; the empirical Sharpe column needs the factor NAVs |
| S4 | Loadings and CMAs of each sleeve | `run_universe_exhibits.py` | configuration |
| S5 to S7 | Credit loss policy, credit units, sign constraints | set in the supplement | none |
| S8 | Factor performance | `run_factor_history_exhibits.py` | licensed: factor NAVs |
| S9 | Factor correlations and volatilities | `run_factor_history_exhibits.py` | configuration |
| S10 | Currency conversion of the non-USD equity sleeves and of a hedged share class | `run_currency_conversion_exhibit.py` | configuration; the comparison of the two loading routes needs the pricing loadings, which are not distributed |

The consensus forecast is the 10-year arithmetic average of the Horizon Actuarial Services survey of capital market assumptions, August 2026, Exhibit 17, mapped to the sleeves. Insurance-Linked has no survey line, so the decompositions of Exhibit 2 and of S1 and S2 use the other 17 sleeves.

`run_consensus_decomposition_example.py` is a short, self-contained example on the same snapshot. It decomposes the MATF and Consensus forecasts into implied premia with their 95% bands and reproduces the MATF and Consensus rows of Exhibits 2 and S2.

## How to run

Install the released packages into a fresh environment:

```text
pip install factormodels optimalportfolios qis clarabel
```

From this folder, with `MATF_CMA_OUTPUT` set to a folder for the outputs:

```text
python run_provider_exhibits.py
python run_snapshot_tables.py
python run_universe_exhibits.py
python run_compliant_policy.py
python run_factor_history_exhibits.py
python run_currency_conversion_exhibit.py
python audit_current_gls.py --replication . --output <audit folder>
python run_supplement_audit_exhibits.py --evidence <audit folder>
python export_expected_tables.py --evidence <audit folder>
python run_consensus_decomposition_example.py
```

- **Outputs.** Each exhibit is written as LaTeX table rows (`.tex`) or a figure (`.png` or `.pdf`) to `MATF_CMA_OUTPUT`. `run_currency_conversion_exhibit.py` also writes `currency_conversion_claims.json`, the numbers that Section D of the supplement quotes; it skips the numbers that need the pricing loadings with a message. `run_supplement_audit_exhibits.py` also writes `implied_premia_interval_claims.json`, the numbers that Section A of the supplement quotes from Panel B of Exhibit S2.
- **Licensed stops.** `run_snapshot_tables.py` writes Exhibits 3, 5 and S3, then stops at Exhibit 8. `run_factor_history_exhibits.py` writes S9, then stops at S8. Both stop on the missing factor NAVs.
- **Check.** `export_expected_tables.py` compares every configuration-tier exhibit with [expected](expected/README.md).
- **Inputs.** The scripts read the snapshot through `papers/cma_data`, which verifies the SHA-256 of every file against its `MANIFEST.json`.

The portfolio exhibits use the CLARABEL solver through `optimalportfolios`. The article was solved with MOSEK; with CLARABEL every printed value is the same, and the full-precision weights differ by at most 0.004 percentage points.

## Versions

Checked on 30 November 2026 with Python 3.12 and these releases:

| Package | Version |
|---|---|
| factormodels | 0.6.1 |
| optimalportfolios | 10.0.4 |
| qis | 6.1.2 |
| factorlasso | 1.1.0 |
| clarabel | 0.11.1 |
| cvxpy | 1.9.4 |
| pandas | 3.1.1 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| statsmodels | 0.15.0 |
| matplotlib | 3.11.2 |

A different package version can move the last digits of a number; the comparison in `expected` states its tolerances.
