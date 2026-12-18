"""Reproduce the MATF-CMA article and supplement from the September 2026 calibration."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent
PUBLIC = ROOT / "data/public/matf_cma_2026"
PRIVATE_TAG = "2026_matf_cma_model_q3_pe060_20261029"


@dataclass(frozen=True)
class Exhibit:
    """One numbered exhibit, including both panels where applicable."""

    title: str
    files: tuple[str, ...] = ()
    reference: str = ""
    licensed: str = ""

    def status(self, full: bool) -> str:
        if not self.files:
            return "inline"
        if full or not self.licensed:
            return "complete"
        return "partial" if self.reference else "licensed"


EXHIBITS = {
    "1": Exhibit("Balanced allocation", ("exhibit_provider_saa.tex",),
                 "ex01_provider_saa", "providers A-D"),
    "2": Exhibit("Implied factor premia", ("exhibit_provider_decomposition.tex",),
                 "ex02_provider_decomposition", "providers A-D"),
    "3": Exhibit("Eleven factor premia", ("exhibit_nine_factors.tex",), "ex03_factor_premia"),
    "4": Exhibit("Return construction", ("construction_waterfall.PNG",), "ex04_construction_waterfall"),
    "5": Exhibit("Admission audit", ("exhibit_admission_audit.tex",), "ex05_admission_audit"),
    "6": Exhibit("Budgeted policy", ("exhibit_compliant_policy.tex",), "ex06_budgeted_policy"),
    "7": Exhibit("Exceptions"),
    "8": Exhibit("Scenario factor returns", ("exhibit_factor_returns.tex",), licensed="factor NAVs"),
    "9": Exhibit("Policy precision", ("frontier_precision.pdf",), licensed="sleeve returns and factor NAVs"),
    "S1": Exhibit("Residual visibility", ("exhibit_residual_visibility.tex",),
                  "s1_residual_visibility", "Provider B share"),
    "S2": Exhibit("Conditional intervals", ("exhibit_interval_half_widths.tex", "implied_premia_intervals.pdf"),
                  "s2_interval_half_widths", "providers A-D"),
    "S3": Exhibit("Factor construction", ("exhibit_factor_construction.tex",),
                  "s3_factor_construction", "empirical Sharpe ratios from factor NAVs"),
    "S4": Exhibit("Loadings and CMAs", ("exhibit_cma_snapshot.tex",), "s4_loadings_and_cmas"),
    "S5": Exhibit("Credit loss assumptions"),
    "S6": Exhibit("Credit units"),
    "S7": Exhibit("Sign restrictions"),
    "S8": Exhibit("Factor performance", ("exhibit_risk_factors_perf.tex",), licensed="factor NAVs"),
    "S9": Exhibit("Factor correlations", ("exhibit_risk_factors_corr.tex",), "s9_factor_correlations"),
    "S10": Exhibit("Currency conversion", ("exhibit_currency_conversion_usd.tex",
                                           "exhibit_currency_conversion_chf.tex"), "s10_currency_conversion"),
}


def select(only, full):
    """Resolve explicit IDs and the graphic group before opening any input files."""
    if only is None:
        return EXHIBITS
    if only.strip().lower() == "figures":
        return {k: v for k, v in EXHIBITS.items() if any(
            name.lower().endswith((".png", ".pdf")) for name in v.files)}
    keys = {part.strip().upper() for part in only.split(",")}
    for key in sorted(keys):
        if key not in EXHIBITS:
            raise ValueError(f"Unknown exhibit {key!r}. Use --list.")
        exhibit = EXHIBITS[key]
        if exhibit.status(full) == "licensed":
            raise ValueError(f"Exhibit {key} requires --mode full and {exhibit.licensed}.")
        if not exhibit.files:
            raise ValueError(f"Exhibit {key} is typeset directly in LaTeX.")
    return {k: v for k, v in EXHIBITS.items() if k in keys}


@dataclass(frozen=True)
class Run:
    """Explicit resources for this invocation."""

    output: Path
    snapshot: Path
    full: bool
    workers: int
    graphics: bool

    @property
    def figures(self):
        return self.output / "figures"

    @property
    def tables(self):
        return self.output / "tables"

    @property
    def checks(self):
        return self.output / "checks"

    @property
    def solver(self):
        return "MOSEK" if self.full else "CLARABEL"


def build(run, selected, manifest):
    """Calculate related panels together, then check the exact frames sent to the writers."""
    from matf import checks, inputs

    def calculate(ids, function, *args):
        try:
            return function(*args)
        except Exception as exc:
            affected = ", ".join(key for key in selected if key in ids)
            raise RuntimeError(f"Exhibit {affected}: {exc}") from exc

    try:
        model = inputs.prepare(run, selected, manifest)
    except Exception as exc:
        raise ValueError(f"Input checks for Exhibit {', '.join(selected)}: {exc}") from exc
    frames = {}
    if selected.keys() & {"1", "2", "S1", "S2"}:
        from matf import providers

        forecasts, held = calculate(("1", "2", "S1", "S2"), providers.forecasts, model, run.snapshot if run.full else None)
        if "1" in selected:
            frames["1"] = calculate(("1",), providers.allocation, model, forecasts, run.solver, run.figures)
        if selected.keys() & {"2", "S1", "S2"}:
            from matf import audit

            diagnostics, supplements = calculate(
                ("2", "S1", "S2"), audit.build, model, forecasts, held, selected, run)
            if "2" in selected:
                frames["2"] = calculate(
                    ("2",), providers.decomposition, model, diagnostics, held, run.figures)
            frames.update(supplements)
    if selected.keys() & {"3", "5", "8", "S3", "S8", "S9"}:
        from matf import factors

        frames.update(calculate(("3", "5", "8", "S3", "S8", "S9"), factors.build, model, selected, run))
    if selected.keys() & {"4", "S4"}:
        from matf import sleeves

        frames.update(calculate(("4", "S4"), sleeves.build, model, selected, run.figures))
    if "6" in selected:
        from matf import policy

        baseline = frames["1"]["weights"]["MATF"] if "1" in frames else None
        frames["6"] = calculate(("6",), policy.build, model, run, baseline)
    if "S10" in selected:
        from matf import currency

        frames["S10"] = calculate(("S10",), currency.build, run)
    checks.verify(run, selected, frames, manifest)
    if "9" in selected:
        from matf import policy_precision

        calculate(("9",), policy_precision.build, model, run)


def execute(run, selection):
    """Keep all products and the success or failure record under a fresh destination."""
    graphics = run.graphics
    for protected in (ROOT.parents[2], run.snapshot):
        if run.output.is_relative_to(protected):
            raise ValueError(f"Output inside protected paper files: {run.output}")
    if run.output.exists() and (not run.output.is_dir() or any(run.output.iterdir())):
        raise ValueError(f"Use a new or empty output directory: {run.output}")
    for directory in (run.figures, run.tables, run.checks):
        directory.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    manifest = dict(status="failed", mode="full" if run.full else "public",
                    solver=run.solver, snapshot=run.snapshot.name, python=platform.python_version(),
                    exhibits={}, workers=run.workers)
    selected = {}
    try:
        for key, item in selection.items():
            status = item.status(run.full)
            files = [f for f in item.files if not graphics or not f.endswith(".tex")]
            reason = item.licensed if status in {"partial", "licensed"} else ""
            if status in {"complete", "partial"}:
                selected[key] = item
            else:
                files = []
            manifest["exhibits"][key] = dict(title=item.title, coverage=status, files=files, omitted=reason)
            print(f"{key:>3}  {status:9}  {item.title}" + (f"  (omitted: {reason})" if reason else ""))
        manifest["versions"] = {name: version(name) for name in (
            "factormodels", "optimalportfolios", "qis", "factorlasso", "cvxpy", "numpy",
            "scipy", "pandas", "statsmodels", "matplotlib", run.solver.lower())}
        manifest["graphics_only"] = graphics
        manifest["snapshot_manifest_sha256"] = sha256(
            (run.snapshot / "MANIFEST.json").read_bytes()).hexdigest()
        shared = ROOT.parents[1] / "cma_data"
        sources = [ROOT / "run_replication.py", *sorted((ROOT / "matf").glob("*.py"))]
        sources += [shared / f"{name}.py" for name in (
            "__init__", "benchmarks", "consensus", "loaders", "local_path", "universe")]
        manifest["source_sha256"] = {
            f.relative_to(ROOT.parents[1]).as_posix(): sha256(f.read_bytes()).hexdigest()
            for f in sources}
        manifest["reference_sha256"] = {
            e.reference: sha256((ROOT / "expected" / f"{e.reference}.csv").read_bytes()).hexdigest()
            for e in selected.values() if e.reference}
        build(run, selected, manifest)
        expected = {f for e in manifest["exhibits"].values() for f in e["files"]}
        actual = {f.name for f in run.figures.iterdir() if f.is_file() and f.stat().st_size}
        if actual != expected:
            raise ValueError(f"Unexpected or missing manuscript outputs: {sorted(expected ^ actual)}")
        manifest["outputs"] = {f.relative_to(run.output).as_posix(): sha256(f.read_bytes()).hexdigest()
                               for d in (run.figures, run.tables, run.checks)
                               for f in sorted(d.glob("*")) if f.is_file()}
        if "9" in selected:
            manifest["bootstrap_runs"] = {
                f.parent.name: sha256(f.read_bytes()).hexdigest()
                for f in sorted((run.output / "bootstrap").glob("seed*/run_manifest.json"))}
            if set(manifest["bootstrap_runs"]) != {"seed42", "seed43", "seed44"}:
                raise ValueError("Exhibit 9 requires a receipt for each of the three seeds")
        manifest["status"] = "passed"
        counts = Counter(e["coverage"] for e in manifest["exhibits"].values())
        print("  ".join(f"{n} {label}" for label, n in counts.items()))
        print(f"{len(actual)} manuscript files, {manifest['tables_checked']} reference tables, "
              f"{manifest['cells_checked']:,} cells matched. Output: {run.output}")
    except Exception as exc:
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["elapsed_seconds"] = round(monotonic() - started, 3)
        (run.output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    """Parse CLI options without loading scientific packages for --list or --help."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="show coverage and manuscript filenames")
    parser.add_argument("--only", help="comma-separated IDs (4,S2) or figures")
    parser.add_argument("--output", type=Path, help="new or empty directory outside the repository")
    parser.add_argument("--mode", choices=("public", "full"), default="public")
    parser.add_argument("--snapshot", type=Path, help="licensed calibration directory for full mode")
    parser.add_argument("--workers", type=int, default=4, help="Exhibit 9 worker processes")
    args = parser.parse_args()
    full = args.mode == "full"
    try:
        selection = select(args.only, full)
        graphics = (args.only or "").strip().lower() == "figures"
        if args.list:
            for key, item in selection.items():
                files = [f for f in item.files if not graphics or not f.endswith(".tex")]
                print(f"{key:>3}  {item.status(full):9}  {item.title}  {', '.join(files)}"
                      + (f"  [licensed: {item.licensed}]" if item.licensed else ""))
            return
        if not args.output or args.workers < 1:
            parser.error("supply --output and a positive worker count")
        if full != bool(args.snapshot):
            parser.error("--mode full and --snapshot must be used together")
        snapshot = args.snapshot.resolve() if full else PUBLIC
        if full and (snapshot.name != PRIVATE_TAG or not snapshot.is_dir()):
            parser.error(f"expected licensed calibration directory {PRIVATE_TAG}")
        sys.dont_write_bytecode = True
        os.environ["MPLBACKEND"] = "Agg"
        execute(Run(args.output.resolve(), snapshot, full, args.workers, graphics), selection)
    except Exception as exc:
        parser.exit(1, f"Replication failed: {exc}\n")


if __name__ == "__main__":
    main()
