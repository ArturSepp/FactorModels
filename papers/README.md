# Research paper workspaces

*Author: [Artur Sepp](https://github.com/ArturSepp)*

Software: [FactorModels](https://github.com/ArturSepp/FactorModels).
Citation: [CITATION.cff](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff).

The maintainer's local workspace holds two companion studies:

| Local directory | Subject | Public status |
| --- | --- | --- |
| `matf_cma_jpm_2026/` | Tradable factors, capital market assumptions and strategic allocation | Replication of the configuration tier public; manuscript, evidence and licensed inputs private |
| `achievable_sharpe_faj_2026/` | Achievable Sharpe, factor access and universe selection | Entirely ignored; no redistribution approved |

[public_paths.txt](public_paths.txt) lists every public file under this directory, one per
line. Every other path here is ignored and absent from public checkouts, and no paper file
enters the package distributions. `tools/paper_public_paths.py` writes the ignore rules
from the list; `tests/test_paper_protection.py` checks that the tracked files, the ignore
rules and the imports of the public files agree with it.

The public part of MATF-CMA is its replication folder: the code of every exhibit, the
public snapshot of the frozen calibration, the expected tables and the tests.
[matf_cma_jpm_2026/replication/README.md](matf_cma_jpm_2026/replication/README.md)
describes what it reproduces and how to run it. The replication calls FactorModels for
factor analytics and OptimalPortfolios for allocation. No consumer dependency is added to FM.

The shared `cma_data` layer resides in this directory. Its loader modules are public; its
snapshots, licensed histories and local exporter stay private. Local settings.yaml files
select it through CMA_DATA_PATH. Immutable snapshots retain their provenance; MATF-CMA and
FAJ pin their numerical vintages independently. Historical inputs and outputs remain
preserved. See [AGENTS.md](AGENTS.md) for preservation and execution rules.
