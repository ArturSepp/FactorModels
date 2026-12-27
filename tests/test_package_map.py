"""Keep the handbook package map connected to importable implementation modules."""

from importlib import import_module
from pathlib import Path
import re


def test_package_map_module_paths_import():
    """Every dotted FactorModels path on the page must name an importable module."""
    page = Path(__file__).resolve().parents[1] / "docs" / "package_map.md"
    modules = set(re.findall(r"\bfactormodels(?:\.[a-zA-Z_]\w*)+", page.read_text(encoding="utf-8")))
    assert modules
    for name in sorted(modules):
        assert import_module(name).__name__ == name
