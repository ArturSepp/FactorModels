# Research paper workspaces

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-10-25](https://github.com/ArturSepp/FactorModels/commit/14cbf4238f3dd5cf017d4877c4c02aa52bfa398d)*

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

The [MATF-CMA replication guide](matf_cma_jpm_2026/replication/README.md) maps each
article and supplement exhibit to the [single runner](matf_cma_jpm_2026/replication/run_replication.py).
The public snapshot reproduces 14 manuscript files and checks 12 reference tables.
The full run uses licensed inputs to complete five panels and generate all 17 files.
The paper calls FactorModels for factor analytics and OptimalPortfolios for allocation.
These paper dependencies stay outside the FactorModels library.

The shared `cma_data` layer resides in this directory. Its loader modules are public; its
snapshots, licensed histories and local exporter stay private. Local utilities can use their own settings. The MATF-CMA
runner selects a specific snapshot explicitly. Immutable snapshots retain their provenance; MATF-CMA and
FAJ pin their numerical vintages independently. Historical inputs and outputs remain
preserved. See [AGENTS.md](AGENTS.md) for preservation and execution rules.
