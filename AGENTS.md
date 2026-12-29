# FactorModels contributor instructions

## Scope and package ownership

FactorModels (FM) owns factor construction, complete fitted factor models,
generalized least squares (GLS), capital market assumption (CMA) analytics and
method-specific reports. It uses QuantInvestStrats (`qis`) and FactorLasso for
shared analytics and statistical estimation. OptimalPortfolios consumes supplied
alphas and covariance; application-specific recipes, providers and scheduling
belong to downstream consumers. The library must not import those consumers.

Follow the current task's explicit scope. Historical migration decisions are not
blanket permission for new public-interface or numerical changes. Keep the
canonical `factormodels` interface without retired-package forwarding modules or
an OptimalPortfolios compatibility extra. Numerical changes require explicit
authorisation and independent reference evidence.

## Research papers

Follow [the paper workspace rules](papers/AGENTS.md) for work under `papers/`.
Use `papers/tpa/` for the private total portfolio approach (TPA) study. Its
`paper/drafts/` directory holds the earlier manuscripts and their LaTeX assets.
Keep that history with TPA. The MATF-CMA study remains in `papers/matf_cma_jpm_2026/`.
Only paths listed in [the public file list](papers/public_paths.txt) belong in Git.
Keep paper code and data out of the library and package distributions.

## Environment and outputs

The user authorized Stage 8 publication and activation on 2026-11-19. Publish the
qualified FM 0.6.0 release and verify its installed downstream cohort; retain the
Stage 7 environments and artifacts as historical controls. Release builds and
consumer installations use separate external workspaces/environments, without
unrelated dependency upgrades.

For the authorized Stage 7 native-result qualification (2026-11-19), the fresh
`C:\Python\FactorModelsNativeArtifacts312\Scripts\python.exe` supplies FM tests,
lint and documentation tools with the frozen numerical dependencies. Documentation
tools have a separately resolved compatible dependency set; private ROSAA runtime
environments and all historical controls remain unchanged. This exception is for
local verification, not publication or production activation.

Use the portable source, lint, test, build and documentation commands in
[CONTRIBUTING.md](CONTRIBUTING.md). Work from an external checkout for builds and
keep environments, caches, reports and temporary output outside synchronised
folders. Select the declared dependency groups and use the reviewed lockfile.

- On this Windows workspace, always use **uv-managed Python 3.12** to create or repair
  environments, including build and test environments. Never use a Codex runtime, system
  Python, the `py` launcher or a bare `python` command as the base interpreter.
- In PowerShell set
  `$base = Join-Path $env:APPDATA 'uv\python\cpython-3.12-windows-x86_64-none\python.exe'`.
  If missing, run `uv python install 3.12` and recheck. If uv is off PATH, use
  `C:\Python\ArturSepp312\Scripts\uv.exe`. Stop if the managed runtime is unavailable.
- Keep environments under `C:\Python`. Never create, use or install into an environment in
  OneDrive. Report any existing OneDrive environment for removal.
- If the environment is missing, run `& $base -m venv C:\Python\FactorModels312` before
  invoking any setup helper that requires the environment to exist.
- For repairs, back up `pyvenv.cfg` and the launchers. Preserve installed packages. For a
  standard Python 3.12 venv run `& $base -m venv --upgrade --without-pip C:\Python\FactorModels312`.
  For a uv-created 3.12 environment (`uv =` in `pyvenv.cfg`), update only `home` to the
  directory returned by `Split-Path -Parent $base`. Preserve uv's launchers and settings.
- After creation or repair, run the environment's `Scripts\python.exe` with
  `-I -B -c "import encodings, sys; print(sys.version, sys.prefix, sys.base_prefix)"`.
  Verify Python 3.12, the intended environment and the managed base directory before proceeding.
- Use `C:\Python\FactorModels312\Scripts\python.exe` for Python, tests, lint and package installation.
  Before any uv project command, set `$env:UV_PROJECT_ENVIRONMENT = 'C:\Python\FactorModels312'`
  in the same shell. Never let uv create a checkout-local `.venv`. For `uv pip`, pass
  `--python C:\Python\FactorModels312\Scripts\python.exe`.

On the registered maintainer Windows/OneDrive workspace, use
`C:\Python\FactorModels312\Scripts\python.exe`. Never create or use a virtual
environment, cache, build or temporary output tree inside OneDrive. Before manual
Python or check commands, dot-source the workspace
`ArturSepp/scripts/repo_governance/Enter-AgentRepo.ps1` for this repository. The
registered launcher provides `check`, `test`, `verify` and `docs` tasks. Run full
verification from the repository root.

~~~powershell
& "$env:USERPROFILE\OneDrive\analytics\my_github\ArturSepp\scripts\repo_governance\Invoke-Repo.ps1" -Task verify
~~~

Generated state belongs under the external `AGENT_LOCAL_ROOT`; project `uv` operations must
set `UV_PROJECT_ENVIRONMENT` to the external environment explicitly. Preserve any
frozen historical environment and use a separate environment for candidate work.

<!-- BEGIN PRIVATE CI -->
## Local verification and private CI

- Run focused checks locally while editing. Before an authorised push, run the repository's
  local verification (use `Invoke-Repo.ps1 -Task verify` where registered). Batch related,
  verified commits into one push per milestone. Keep unrelated changes separate.
- The $12 monthly GitHub Free compute allowance is shared across each billing owner's
  private repositories. Keep paid usage at $0 with the spending limit enabled.
  Keep standard public CI intact. It does not consume this allowance.
- Before triggering private CI, check the owner's remaining allowance against the estimated
  cost of all jobs, using recent runtimes and accounting for runs in flight.
  Reserve room for required checks. Defer optional runs if usage is unknown. When the
  remaining allowance cannot cover a run, continue locally and report CI as pending
  until the allowance resets.
- Check the exact commit for queued, running or successful checks before dispatching.
  Avoid duplicate runs and empty trigger commits. Diagnose failures locally and retry
  only affected jobs when possible. Retry a billing failure only after the block clears.
- Preserve required PR, packaging and release checks. Report local results separately
  from hosted CI. Never bypass checks, enable paid usage or change repository visibility
  to work around a limit.
<!-- END PRIVATE CI -->

<!-- BEGIN ENVIRONMENT REUSE -->
## Environment reuse and cleanup on Windows

- Reuse `C:\Python\FactorModels312` across branches, worktrees, tests, examples,
  documentation and retries. Check `sys.prefix` and the imported source path. Never
  repoint a shared editable install to another checkout. Use a fresh process or output
  directory for repeat runs. Do not create persistent environments per stage or task.
- Preserve explicitly required paper, production, candidate and rollback environments.
  Historical run instructions do not authorise recreating them. Never replace a missing
  production environment with a different version. Follow its qualification procedure.
- For a required clean install, use approved inputs locally or in an existing CI job.
  Locally use at most one temporary `C:\Python\FactorModelsCheck312`. Run independent profiles
  sequentially from empty installs. Keep all existing test and isolation requirements.
  Never nest environments or accumulate package copies inside an existing environment.
- If the temporary path is occupied, report it and stop that check. Never choose another
  name or clear a pre-existing path. Set `UV_PROJECT_ENVIRONMENT` to the exact target
  and use its explicit interpreter. Save versions, artifact hashes and results before cleanup.
- In `finally` restore prior settings and remove only the temporary installation created by
  this run, including on failure. First verify ownership, the resolved absolute path, absence
  of links or junctions that could redirect deletion, and that no process is using it.
  Preserve shared caches. Removing any pre-existing environment needs explicit approval.
- Compare `C:\Python` before and after installation or release work. Report any residue.
  A completed check leaves no new temporary environment, package tree or build directory.
<!-- END ENVIRONMENT REUSE -->

<!-- BEGIN LOCAL RUNNERS -->
## Local Python runners (mandatory)

- Every local runner, including research scripts, backtests, diagnostics, examples and
  paper replication scripts, must define `class Locals(Enum)` and `run_local(local: Locals)`.
  This applies in every directory, even for a single case. Keep any additional parameters.
- The `if __name__ == '__main__':` guard must contain only a direct call to
  `run_local(local=Locals.<CASE>)` with an explicit enum member. Preserve the user's selected
  case and settings when editing. Put any run-all logic inside the dispatcher.
- Never replace `Locals` or `run_local` with `main()`, wrap the local entry point in `main()`,
  or route it through a command-line parser. If a CLI is needed, keep it separate and
  have it call `run_local(local=...)`.
<!-- END LOCAL RUNNERS -->

## Public API and tests

Export new research features from their subpackage only. A proposal for a root
export must name a call site in a consumer or a paper workspace. Add a name to
`factormodels.api.CORE_API` only if its docstring has an `Args:` or `Attributes:`
block.

Use Google-style docstrings, explicit module exports and root `__all__`. The root
public export list is the canonical package application programming interface
(API). Test canonical objects and their contracts. Keep deterministic synthetic
fixtures free of private data and provider dependencies. Source-adjacent tests
are shipped for installed-wheel checks; top-level tests hold package acceptance
contracts. Examples define a `Locals` enum and an explicit `run_local(local=...)` entry point,
as in QIS and StochVolModels; existing integer values remain accepted. They run
offline unless they explicitly describe an optional acquisition action.

Every fitted result states cutoff, ordering, return transformations, annualisation,
currency when supplied, selected residual policy and relevant provenance. The
`qis.RiskModel` is an interchange view, not the complete fitted result. Preserve
full selected covariance; label diagonal-reference decompositions explicitly.

Read the [shared documentation standard](https://github.com/ArturSepp/ArturSepp/blob/main/docs/documentation_standard.md)
before substantive reader-facing documentation edits. Every human-authored reader page uses the
linked author, owning FactorModels repository, `CITATION.cff` and verified First recorded links
shown in `docs/api.md`. Preserve and explain verified earlier sources for transferred articles;
new uncommitted pages keep an author-only byline until commit evidence exists. Maintain `LICENSE`,
supplemental notices, `CITATION.cff`, the README citation and `CHANGELOG.md`.
Version metadata must agree. Keep generated analyses and private inputs out of
source distributions and the public repository. The exception for Git is a
figure registered in `tools/docs_analytics/registry.json` and generated from
seeded synthetic inputs by a named producer. Commit it under `docs/images/`
with `analytics_manifest.json`.

## Paper and project workspaces

Follow `$oss-quant-stack` A7 for the distinction between manuscripts with a venue
and work in `projects/`, and for the boundary between repository and workspace tests.

```
papers/    manuscripts with a venue and their replication
projects/  untracked working papers and research projects; never staged
```

## Generated shared instructions

The block below is generated from the maintainer's shared instruction source.
Amend that source and run its scoped producer; do not hand-edit the block or
change unrelated repository emissions. The current task's authorisation defines
which files and public-interface changes are in scope.

<!-- ===== SHARED AGENT CORE (consumer variant) — begin =====
     Generated from SHARED_AGENT_CORE.md in the maintainer's project knowledge. Do not hand-edit
     between these markers — propose the change to the maintainer instead. Variants: builder
     (qis) / consumer / standalone. Centred EW variance from agent core v1.9.
     Last synced 2026-12-29, agent core v1.8; scoped FactorModels amendment -->

## Domain invariants

Not inferable from any single file, and the source of numerically wrong code that runs clean:

- **EW variances follow one convention.** Centre on the weighted mean at the estimation
  date, normalise the weights by their actual sum and divide the weighted sum of squares
  by `W - Q / W`. The rule covers a variance, a covariance and the residual variance that
  enters a covariance `B F B' + D` built with the same fitted loadings: the loadings
  already carry the noise that the fit absorbed, so a deduction for fitted slopes counts
  it twice. A divisor `W - h` with the weighted hat trace, or an effective-dof divisor,
  estimates the error variance for standard errors and GLS weights only. The centred
  estimate equals `pandas.ewm().var()` and `.cov()`. Subtracting `qis.compute_ewm(x)` from
  `x` and then taking a second moment understates a variance by `(N-1)^2 / (N (N+1))` and
  is not used. Betas and correlations do not depend on the level.
- For demeaned EW estimates in QIS use `qis.compute_ewm_covar_tensor` or
  `qis.compute_ewm_vol` with `mean_adj_type=qis.MeanAdjType.EWMA`, or
  `qis.estimate_rolling_ewma_covar(demean=True)`.
- **No look-ahead, anywhere in a backtest path.** A weight decided at *t* is applied over
  *[t, t+1]*. Estimation is point-in-time: `MeanAdjType.INSAMPLE` subtracts a full-sample mean
  and is therefore forward-looking — correct for a descriptive exhibit, wrong inside a backtest.
- **Return convention is stated, never implied** — `qis.to_returns(..., is_log_returns=...)`.
  Annualisation follows from the frequency; never silently switch convention, frequency, or
  annualisation factor.
- **Sharpe has three explicitly labelled conventions** in `qis`; excess variants need
  `PerfParams.rates_data`. State which one a number uses.
- **`qis.BootstrapType.STATIONARY` wraps circularly from qis 5.1.0.** Any result resampled under
  an earlier version does not reproduce.
- One convention per concept across the stack. If two packages disagree, that is a bug to
  report, not a difference to accommodate.

## Use the stack before you write it

This package consumes `qis` (analytics, backtesting, risk, stress testing and reporting) and
`factorlasso` (statistical estimation and fitted-data containers). FactorModels owns the
complete factor construction and estimation pipeline that connects them. Its finite outputs
are factor definitions, net asset value (NAV) histories and fitted loadings/covariance for an asset universe; document
which construction stages are available and each object's downstream usage. OptimalPortfolios consumes
explicit alphas and covariance for optimisation. Reimplementing an upstream capability is
a defect, not a convenience.
Triggers — stop and check the export list before writing: backtest, rebalance, turnover,
drawdown, Sharpe, volatility target, bootstrap, resample, unsmooth, covariance, correlation,
regime, hedge ratio, factsheet, tracking error, realised tracking error, information ratio,
benchmark beta, marginal contribution, risk contribution.

- **The hard stop:** a `for` loop over dates accumulating a position, a weight or a P&L is
  `qis.backtest_model_portfolio`. The hand-rolled version gets drift adjustment wrong — `qis`
  holds *units* between rebalancings, not weights.
- **Never hand-roll `d' Σ d`, a beta ratio, or a tracking-error (TE) decomposition.** Ex-ante tracking error,
  factor exposures, benchmark beta and marginal TE come from `qis.RiskModel`, built from
  fitted FactorModels output via `factormodels.build_risk_model`; supplied covariance uses
  `qis.RiskModel(covar={date: covariance})`. Realised ex-post TE is
  `qis.compute_ewma_realised_tracking_error` (EWMA series), and whole-sample TE/IR scalars are
  `qis.compute_te_ir_errors`.
- **Never invent a symbol.** Set `$py` to the repository’s Python executable.
  List all declared exports, including names loaded on demand, with
  `& $py -c "import factormodels; print(factormodels.__all__)"`.
  For QIS, use `& $py -c "import qis; print(qis.__all__)"`.
  `qis.api.CORE_API` documents the core subset. Check keywords with `help(qis.<symbol>)`.
  Report missing symbols before writing code that depends on them.
- **If you genuinely must reimplement**, name the rejected stack symbol and why, in a comment on
  the line above the definition — that turns a silent divergence into a reviewable decision.
- Never introduce `quantstats`, `pyfolio`, `empyrical`, `ffn`, `bt`, or an ad-hoc statistics
  layer.

## Verification loop

- Plan → patch → verify. Name the verification command and its result when proposing a patch.
- A second pass is mandatory where a plausible patch can be numerically wrong and still run
  clean: estimation windows, weight normalisation, annualisation, constraint construction,
  anything resampled. Verify against a reference computed a different way, and say which.
- Prove a new test fails before trusting that it passes: reintroduce the defect, watch it fail,
  restore.

## Escalation and scope

- Stop and propose before proceeding when a change would exceed roughly five files, alter a
  public signature, or touch a numerical path.
- Never change numerical results, random seeds, or computed values unless the change is the
  request.
- A public-signature change carries a `CHANGELOG.md` entry and a version bump in the same
  change. Removing a keyword argument from a function taking `**kwargs` is a silent break — the
  caller's keyword is swallowed and nothing raises. Treat it as breaking.
- Do not refactor beyond the requested scope. Propose the wider change; do not perform it.

## Concurrent sessions

More than one agent or session may work on this checkout at the same time, so a file can change
between your read of it and your write.

- Re-read a file from disk immediately before editing it. Never write a file from an earlier
  read: a whole-file write from a stale copy silently reverts another session's work.
- Prefer minimal anchored edits over whole-file replacement. If the on-disk content is not what
  you expected, stop and reconcile your change onto the current content rather than overwrite.

## Agent-generated artifacts

All agent-generated roadmaps, execution plans, audits, reports, handoffs, and other working
outputs live under the repository-root `agents/` directory, which is local and ignored by Git.
Never create `ROADMAP_*.md`, `Claude outputs/`, `Codex outputs/`, or similar agent-output
artifacts at the repository root. Name feature roadmaps `agents/ROADMAP_<feature>.md`. An
execution request names the file and stage. A stage is complete when its stated verification
command passes; its out-of-scope list is binding.

<!-- ===== SHARED AGENT CORE — end ===== -->
