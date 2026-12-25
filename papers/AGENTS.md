# Paper workspaces

This contract covers manuscripts with a venue. Work before a venue belongs in
the untracked `projects/` folder. Repository tests do not import from `papers/`
or `projects/`. Each workspace keeps its tests in `replication/tests/`.

Follow the [repository instructions](../AGENTS.md) for package ownership and
external environments. The [paper index](README.md) describes the two studies.

## Where work belongs

- `tpa/` is the private workspace for the total portfolio approach (TPA) study.
  Use `tpa/paper/` for the current manuscript and exhibits, `tpa/replication/`
  for the five-year study and `tpa/agents/` for its research records.
  The earlier FAJ v5, v7 and v9 manuscripts now live in `tpa/paper/drafts/`.
  Preserve each PDF, TeX source, figure and local style file together. These
  are historical drafts. There is no separate replication or refresh step for them.
- `matf_cma_jpm_2026/` remains the MATF-CMA article and supplement workspace.
  Follow its [replication guide](matf_cma_jpm_2026/replication/README.md).
  Public mode uses the included data. Full mode requires a licensed snapshot
  supplied explicitly with `--snapshot`.
- `cma_data/` holds the shared loaders and private snapshots. Keep a single
  shared copy. Preserve each study's recorded inputs and calibration. Give
  new calibrations distinct tags and leave existing snapshots unchanged.

## Publication and preservation

[public_paths.txt](public_paths.txt) lists every public file under `papers/`.
Keep TPA entirely private. Never force-add manuscripts, drafts, licensed inputs,
private evidence, presentations, correspondence or agent records. New public paths
require the owner's approval. After approval, update the list, run
`tools/paper_public_paths.py --write` with the registered FactorModels interpreter
and check `tests/test_paper_protection.py`. Public paper files may import only
released packages and other listed files. Exclude all paper files from wheels
and source distributions.

Keep repository-wide migration records in the repository's ignored `agents/`
directory. Preserve historical layouts, dated plans, receipts, numerical outputs
and seeds. Paper workflows may use OptimalPortfolios for optimisation and private
downstream packages for research. FactorModels library code must not import
paper modules or downstream consumers.

## Local execution

Dot-source `Enter-AgentRepo.ps1` for FactorModels before manual checks. Use separate
processes and local source exports outside OneDrive. Route caches, temporary files
and generated exhibits to the appropriate `AGENT_LOCAL_ROOT`.

For MATF-CMA use the approved read-only paper environment at
`C:/Python/FactorModelsPapers312/Scripts/python.exe`. For TPA follow the private
`tpa/replication/README.md` and the dated launcher for the study's Rosaa interpreter,
pinned dependencies and input paths. Preserve historical environments. A workspace
move does not authorise a refit or a change to numerical results.
