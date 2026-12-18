# Expected values of the configuration-tier exhibits

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-11-30](https://github.com/ArturSepp/FactorModels/commit/975c593dd59c59cbf77494c4dbb45b0fbc1e4ab2)*

[FactorModels](https://github.com/ArturSepp/FactorModels) · [Software citation](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff)

One CSV per exhibit that the public snapshot reproduces, frozen from a run on `data/public/matf_cma_2026` with the released packages. The forecasts are MATF and Consensus only. Every file has the columns `panel`, `row`, `column`, `value`, and numbers keep their full precision.

| File | Exhibit |
|---|---|
| `ex01_provider_saa.csv` | Exhibit 1: optimal weights and statistics of the benchmark, MATF and Consensus books |
| `ex02_provider_decomposition.csv` | Exhibit 2: implied premia and squared Sharpe accounting, MATF and Consensus |
| `ex03_factor_premia.csv` | Exhibit 3: factor premia, their components, volatility and ratio |
| `ex04_construction_waterfall.csv` | Exhibit 4: the declared channels behind the construction chart |
| `ex05_admission_audit.csv` | Exhibit 5: admission audit per sleeve and the Cap 3 row |
| `ex06_budgeted_policy.csv` | Exhibit 6: admissions, statistics and weights of the baseline and budgeted policies |
| `s1_residual_visibility.csv` | Exhibit S1: visibility, expected share and the MATF share of the residual score |
| `s2_interval_half_widths.csv` | Exhibit S2: residual score and interval half-widths, MATF and Consensus |
| `s3_factor_construction.csv` | Exhibit S3: baskets, volatility targets and long-run inputs, without the empirical Sharpe column |
| `s4_loadings_and_cmas.csv` | Exhibit S4: loadings, total CMAs, R², alpha, residual volatility and volatility per sleeve |
| `s9_factor_correlations.csv` | Exhibit S9: correlations and volatilities of the factor covariance |
| `s10_currency_conversion.csv` | Exhibit S10: the conversion terms of both panels, from `data/public/currency_conversion_2026.csv` |

## How to compare

The [single runner](../README.md) checks the emitted panels in the same execution. Run it from the replication directory.

```sh
python run_replication.py --output ../../../../matf-check
```

See `checks/comparison.csv` for each table's cell count, maximum absolute gap and tolerance. The S2B plotted points and flags have a separate check in `checks/implied_premia_interval_claims.json`. Output folders must be new or empty. The references here are read-only.

The comparison holds every number to within 1e-12, and the portfolio weights and statistics of Exhibits 1 and 6 to within 1e-6, since they come from a numerical optimiser (CLARABEL). Text cells must match exactly.

Exhibits 1 and 6 of the article were solved with MOSEK. With CLARABEL every printed value is the same, and the full-precision weights differ from the MOSEK solution by at most 0.004 percentage points.

For licensed runs, the solver comparison uses the documented 0.004 percentage point bound (0.00004 in decimals) for Exhibits 1 and 6 on common public panels. Additional private observations have no public reference CSV.
