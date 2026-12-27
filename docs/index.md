---
myst:
  html_meta:
    description: >-
      Fit multi-asset factor models to your own price data in Python. Estimate factor exposures and portfolio covariance, then infer factor risk premia from asset forecasts.
---

# FactorModels: Python software for multi-asset factor models

<a id="factormodels"></a>

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-10-18](https://github.com/ArturSepp/FactorModels/commit/2e23f5a9334fe2c44a5acfa028e0ac3e368f93a0)*

Implemented in [FactorModels](https://github.com/ArturSepp/FactorModels).
Software citation: [CITATION.cff](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff).

Use your own price histories to fit a multi-asset factor model in Python.
Estimate each asset's factor exposures and the covariance matrix for a portfolio
risk calculation. With asset return forecasts, infer the factor risk premia
those forecasts imply.

[Fit a rolling factor model from CSV files](rolling_factor_covar_from_csv.md) or
[run the synthetic reference workflow](reference_workflows.md). Both lead to a
[completed model](completed_model.md) with dated loadings and covariance.
The [GLS factor risk premia guide](gls_factor_premia.md) connects a fitted model
to annual arithmetic forecasts using an explicit mean bridge and log-risk approximation.
Read the Docs hosts
the [online documentation](https://factormodels.readthedocs.io/en/latest/). Committed-source
links identify their stated revision; the local guides describe the checked-out source.

## Installation and documentation versions

Install the package with pip.

```console
python -m pip install factormodels
```

The [stable handbook](https://factormodels.readthedocs.io/en/stable/) follows the
released documentation; [latest](https://factormodels.readthedocs.io/en/latest/)
follows the development branch and can include changes after a release. Check
your installed version with `python -m pip show factormodels` and consult the
[changelog](https://github.com/ArturSepp/FactorModels/blob/main/CHANGELOG.md).

Library APIs are installed by pip. Scripts under `examples/` belong to the
[source checkout](https://github.com/ArturSepp/FactorModels), so run their commands
from that checkout. The [README quickstart](https://github.com/ArturSepp/FactorModels#five-minute-quickstart)
also supplies its inputs and works with the installed package alone. See
[CONTRIBUTING.md](https://github.com/ArturSepp/FactorModels/blob/main/CONTRIBUTING.md)
for build instructions. The optional [OptimalPortfolios handoff](integration.md)
has its own dependency requirements.

## Handbook

```{toctree}
:maxdepth: 2

rolling_factor_covar_from_csv
completed_model
construction
factor_covariance_hcgl
gls_factor_premia
cma_diagnostics
reference_workflows
integration
equity_fx_risk
package_map
api
api_reference
gls_contracts
migration
licensing
```

Start with the completed model: definitions and histories, fitted loadings, selected
covariance, diagnostics and provenance. Loading supplied inputs, fitting them,
exporting tables and consuming risk in another package are explicit separate steps.
FactorLasso supplies statistical estimation, OptimalPortfolios consumes alphas
and covariance for optimisation, and QIS supplies portfolio risk and stress
reports. The [integration guide](integration.md) describes these handoffs.
