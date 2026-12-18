"""Verified inputs and calibration channels shared by the exhibits."""
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "data/public/matf_cma_2026"
CURRENCY = PUBLIC.parent / "currency_conversion_2026.csv"
CURRENCY_HASH = "99298f67ee3935d9e26738203d5382c47288193b6905abbac1821834b30057e5"
FILES = {"assets.csv", "betas.csv", "factor_premia.csv", "factor_covar.csv",
         "factor_premium_component_inputs.json", "consensus_survey_lines.csv"}


def load_cma_data():
    """Load the sibling data package without relying on checkout-specific settings."""
    path = ROOT.parents[1] / "cma_data" / "__init__.py"
    name = "_matf_paper_cma_data"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            del sys.modules[name]
            raise
    return sys.modules[name]


def prepare(run, selected, manifest):
    """Check the complete public input set and the licensed resources used by this selection."""
    cma = load_cma_data()
    public, absent = cma.verify_manifest(snapshot_path=PUBLIC)
    if absent or set(public["file_sha256"]) != FILES:
        raise ValueError(f"Public snapshot manifest mismatch, missing {absent}")
    manifest["public_inputs"] = dict(public["file_sha256"])
    if "S10" in selected:
        digest = sha256(CURRENCY.read_bytes()).hexdigest()
        if digest != CURRENCY_HASH:
            raise ValueError("S10 currency_conversion_2026.csv checksum mismatch")
        manifest["public_inputs"][CURRENCY.name] = digest
    model = cma.load_snapshot(tag=run.snapshot.name, snapshots_path=run.snapshot.parent)
    if model.manifest.get("tag") != run.snapshot.name or model.manifest.get("currency") != "USD":
        raise ValueError("Snapshot tag or reference currency differs from the selected calibration")
    if model.manifest["valuation_date"] != "2026-09-30" or model.betas.shape != (18, 11):
        raise ValueError("Expected the September 2026 calibration with 18 sleeves and 11 factors")
    if run.full:
        if model.manifest.get("house_view") is not False:
            raise ValueError("Expected the model calibration with no discretionary overlay")
        if "9" in selected:
            config = {row["Unnamed: 0"]: row["value"] for row in model.manifest["prod_config_snapshot"]}
            if (config.get("covar_estimation_spec.solver") != run.solver
                    or config.get("covar_estimation_spec.reg_lambda_freq_dict") is not None
                    or float(config.get("covar_estimation_spec.reg_lambda", 0)) != 1e-5):
                raise ValueError("Exhibit 9 requires MOSEK and the fixed penalty of 1e-5")
        files = {"providers.csv": ("1", "2", "S1", "S2"),
                 "factor_navs.csv": ("8", "9", "S3", "S8"),
                 "asset_excess_logreturns.csv": ("9",),
                 "pricing_betas.csv": ("S10",), "native_mean_betas.csv": ("S10",)}
        available = model.manifest["file_sha256"].keys() - set(model.absent_files)
        missing = [f"{file} (Exhibit {', '.join(k for k in ids if k in selected)})"
                   for file, ids in files.items() if file not in available and selected.keys() & set(ids)]
        if missing:
            raise ValueError("Missing licensed inputs or hashes: " + ", ".join(missing))
        manifest["licensed_inputs"] = model.manifest["file_sha256"]
    if selected.keys() & {"1", "6", "9"}:
        import cvxpy as cp
        if run.solver not in cp.installed_solvers():
            raise ValueError(f"{run.solver} is required for the selected allocation exhibits")
    return model


def mean_adjustment(inputs):
    """Return all declared pricing adjustments beyond the USD risk loading span."""
    name = 'model_mean_adjustment' if 'model_mean_adjustment' in inputs.assets else 'equity_regional_addon'
    return inputs.assets[name]


def scenario_change(inputs, scenario):
    """Return the exact model scenario increment, preserving native-pricing conventions."""
    name = scenario + '_excess_change'
    if name in inputs.assets:
        return inputs.assets[name]
    return inputs.betas @ inputs.factor_premia_scenarios[scenario]
