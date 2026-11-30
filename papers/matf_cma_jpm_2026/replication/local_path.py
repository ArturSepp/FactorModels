"""
Path resolution for the matf_cma_jpm_2026 replication package.

optimalportfolios-style local_path: locations resolve from an OPTIONAL flat
settings.yaml (searched in this folder, then the paper folder, then papers/),
with defaults relative to this file. Private replication requires its recorded
inputs. Recognized keys: CMA_DATA_PATH, ARCHIVED_SNAPSHOTS_PATH, OUTPUT_PATH,
SNAPSHOT. FAJ recorded analysis receipts also use FAJ_ANALYSES_PATH when relocated.

select_snapshot() returns the calibration the exhibit scripts read: the private
cut when this checkout holds it, else the public snapshot of the same calibration
in data/public, or the tag given by the SNAPSHOT key.

load_cma_data() imports the shared papers/cma_data package by file location
through importlib (registered once in sys.modules) — no sys.path mutation.
"""
# packages
import importlib.util
import sys
from pathlib import Path
from typing import Dict, Optional

REPLICATION_PATH = Path(__file__).resolve().parent
PUBLIC_SNAPSHOT = 'matf_cma_2026'  # public snapshot of the paper calibration, data/public/


def _read_flat_yaml(file_path: Path) -> Dict[str, str]:
    """flat key: value yaml without a yaml dependency; comments and nesting ignored."""
    settings = {}
    for line in file_path.read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0].strip()
        if ':' in line:
            key, value = line.split(':', 1)
            if key.strip() and value.strip():
                settings[key.strip()] = value.strip().strip("'\"")
    return settings


def load_settings() -> Dict[str, str]:
    """merged optional settings.yaml from the search path; earlier locations win."""
    merged: Dict[str, str] = {}
    for folder in (REPLICATION_PATH, REPLICATION_PATH.parent, REPLICATION_PATH.parents[1]):
        candidate = folder / 'settings.yaml'
        if candidate.exists():
            for key, value in _read_flat_yaml(candidate).items():
                merged.setdefault(key, value)
    return merged


def get_cma_data_path(settings: Optional[Dict[str, str]] = None) -> Path:
    """location of the shared papers/cma_data package."""
    settings = load_settings() if settings is None else settings
    if 'CMA_DATA_PATH' in settings:
        return Path(settings['CMA_DATA_PATH'])
    return REPLICATION_PATH.parents[1] / 'cma_data'


def get_snapshot_path(snapshot: str, settings: Optional[Dict[str, str]] = None) -> Path:
    """Resolve a named immutable cut, including a configured historical archive.

    Shared current inputs remain in cma_data; the public snapshot is in data/public.
    A missing historical tag may be read from ARCHIVED_SNAPSHOTS_PATH; loaders still
    verify every manifest hash. A present but invalid cut never falls through to another copy.
    """
    if not snapshot or Path(snapshot).name != snapshot or snapshot in ('.', '..'):
        raise ValueError(f"invalid snapshot tag: {snapshot!r}")
    settings = load_settings() if settings is None else settings
    candidates = [REPLICATION_PATH / 'data' / 'local' / snapshot,
                  REPLICATION_PATH / 'data' / 'public' / snapshot,
                  get_cma_data_path(settings) / 'snapshots' / snapshot]
    if 'ARCHIVED_SNAPSHOTS_PATH' in settings:
        candidates.append(Path(settings['ARCHIVED_SNAPSHOTS_PATH']) / snapshot)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"snapshot {snapshot!r} not found in {candidates}; "
                            "configure ARCHIVED_SNAPSHOTS_PATH for historical cuts")


def select_snapshot(private_snapshot: str, settings: Optional[Dict[str, str]] = None) -> str:
    """The tag of the calibration to read: SNAPSHOT if set, else the private cut if present, else the public one.

    The public snapshot holds the same values as the private cut for every input of the
    configuration-tier exhibits; the licensed inputs it omits stop their exhibits with a message.
    """
    settings = load_settings() if settings is None else settings
    if 'SNAPSHOT' in settings:
        return settings['SNAPSHOT']
    try:
        get_snapshot_path(private_snapshot, settings)
        return private_snapshot
    except FileNotFoundError:
        get_snapshot_path(PUBLIC_SNAPSHOT, settings)  # fails with the searched locations when absent too
        return PUBLIC_SNAPSHOT


def get_output_path(settings: Optional[Dict[str, str]] = None) -> Path:
    """output folder for exhibit files."""
    settings = load_settings() if settings is None else settings
    if 'OUTPUT_PATH' in settings:
        return Path(settings['OUTPUT_PATH'])
    return REPLICATION_PATH / 'figures'


def load_cma_data():
    """import the shared cma_data package by file location and return the module."""
    if 'cma_data' in sys.modules:
        return sys.modules['cma_data']
    package_path = get_cma_data_path()
    init_file = package_path / '__init__.py'
    if not init_file.exists():
        raise ValueError(f"cma_data package not found, got {str(package_path)!r}; "
                         f"set CMA_DATA_PATH in settings.yaml")
    spec = importlib.util.spec_from_file_location('cma_data', init_file,
                                                  submodule_search_locations=[str(package_path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules['cma_data'] = module
    spec.loader.exec_module(module)
    return module
