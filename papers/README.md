# Research paper workspaces

*Author: [Artur Sepp](https://github.com/ArturSepp) / First recorded: [2026-10-25](https://github.com/ArturSepp/FactorModels/commit/14cbf4238f3dd5cf017d4877c4c02aa52bfa398d)*

Software: [FactorModels](https://github.com/ArturSepp/FactorModels).
Citation: [CITATION.cff](https://github.com/ArturSepp/FactorModels/blob/main/CITATION.cff).

FactorModels supports two companion studies. The [MATF-CMA replication guide](matf_cma_jpm_2026/replication/README.md)
is the starting point for readers using the public repository.

| Local directory | Subject | Availability |
| --- | --- | --- |
| `matf_cma_jpm_2026/` | Multi-asset tradable factors, capital market assumptions and strategic allocation | Public replication code and reference data. Full replication requires licensed histories. |
| `tpa/` | Total portfolio approach (TPA), delegation of active risk and implementation with funds | Private manuscript, exhibits and five-year study. |

The earlier FAJ v5, v7 and v9 manuscripts are now part of the TPA draft history.
The local index in `tpa/paper/drafts/README.md` lists each PDF, its LaTeX source
and the accompanying figures. All current work on that study belongs in `tpa/`.

[public_paths.txt](public_paths.txt) lists every public file under this directory, one per
line. Every other path here is ignored and absent from public checkouts, and no paper file
enters the package distributions. `tools/paper_public_paths.py` writes the ignore rules
from the list; `tests/test_paper_protection.py` checks that the tracked files, the ignore
rules and the imports of the public files agree with it.

The [MATF-CMA runner](matf_cma_jpm_2026/replication/run_replication.py) produces the
article and supplement exhibits from the selected inputs.
The public snapshot reproduces 14 manuscript files and checks 12 reference tables.
The full run uses licensed inputs to complete five panels and generate all 17 files.
The paper calls FactorModels for factor analytics and OptimalPortfolios for allocation.
These paper dependencies stay outside the FactorModels library.

The shared [CMA loaders](cma_data/) are public. The licensed histories, private
snapshots and local exporter remain private. MATF-CMA and TPA each use their own
recorded inputs. See [AGENTS.md](AGENTS.md) for preservation and execution rules.
