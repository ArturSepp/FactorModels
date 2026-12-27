"""Public documentation, dependency direction and completed API contracts."""

import ast
from enum import Enum
import json
from pathlib import Path

import factormodels as fm


def test_core_api_is_documented_and_resolves():
    """Every canonical export has an owning documented entry and resolves."""
    root = Path(__file__).resolve().parents[1]
    documentation = (root / "docs" / "api.md").read_text(encoding="utf-8")
    assert len(fm.__all__) == len(set(fm.__all__))
    for name in fm.__all__:
        obj = getattr(fm, name)
        assert obj.__doc__, name
        assert f"`{name}`" in documentation, name
    assert fm.FactorCovarEstimator.__module__ == "factormodels.estimation.estimator"


def test_named_core_has_unique_documented_root_exports():
    """Each entry is a root name with documented arguments or attributes."""
    from factormodels.api import CORE_API

    names = [name for group in CORE_API.values() for name in group]
    assert len(names) == len(set(names)) == 22
    assert set(names) <= set(fm.__all__)
    for name in names:
        obj = getattr(fm, name)
        if isinstance(obj, type) and issubclass(obj, Enum):
            continue
        assert "Args:" in obj.__doc__ or "Attributes:" in obj.__doc__, name


def test_api_guide_distinguishes_core_and_research_names():
    """Check each inventory in its own section, independently of later reference entries."""
    guide = (Path(__file__).resolve().parents[1] / "docs" / "api.md").read_text(encoding="utf-8")
    sections = guide.split("\n## ")
    assert [section.splitlines()[0] for section in sections[1:3]] == ["Core API", "Research API"]

    from factormodels.api import CORE_API

    for group, names in CORE_API.items():
        assert group in sections[1]
        for name in names:
            assert f"`{name}`" in sections[1], name

    owners = {
        f"factormodels.gls_diagnostic.{module}"
        for module in ("sharpe_accounting", "universe_diagnostics", "opportunity",
                       "alpha_uncertainty", "residual_opportunity")
    }
    research = [n for n in fm.__all__ if getattr(getattr(fm, n), "__module__", None) in owners]
    assert len(research) == 30
    for name in research:
        assert f"`{name}`" in sections[2], name


def test_library_has_no_consumer_dependency():
    """Installed numerical modules never import an optimiser or private consumer."""
    package = Path(fm.__file__).resolve().parent
    forbidden = {"optimalportfolios", "ramen", "privateassets"}
    for path in package.rglob("*.py"):
        if "tests" in path.relative_to(package).parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            modules = ([n.name for n in node.names] if isinstance(node, ast.Import)
                       else [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            assert not (set(m.split(".")[0] for m in modules) & forbidden), str(path)


def test_frozen_root_api_survives():
    """Retain the reviewed 0.2.0 root exports alongside subsequent additions."""
    frozen = json.loads((Path(__file__).with_name("root_api_0_2_0.json")).read_text())
    assert frozen["version"] == "0.2.0"
    assert len(frozen["names"]) == len(set(frozen["names"]))
    assert set(frozen["names"]) <= set(fm.__all__)
    assert all(hasattr(fm, name) for name in frozen["names"])
