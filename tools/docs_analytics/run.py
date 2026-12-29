"""List, generate or verify synthetic documentation figures.

Adapted from FactorLasso/tools/docs_analytics/run.py under MIT.
Copyright (c) 2026 Artur Sepp. See registry.py for the permission notice.
"""

import argparse
from enum import Enum
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from tools.docs_analytics.registry import PREVIEWS, ROOT, load_registry
from tools.docs_analytics.validate import MANIFEST, image_record, source_hashes, validate_bundle


def generate(registry: dict, output: Path) -> None:
    """Write all registered previews and their manifest to a new external directory.

    Args:
        registry: Checked document and producer inventory.
        output: New directory outside the checkout.

    Raises:
        ValueError: If the destination exists, is inside the checkout or fails validation.
    """
    output = output.resolve()
    if output.exists() or output.is_relative_to(ROOT):
        raise ValueError("Choose a new output directory outside the checkout")

    import matplotlib

    matplotlib.use("Agg")
    from tools.docs_analytics.hcgl import produce

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp) / "images"
        directory.mkdir()
        config = registry["producers"]["hcgl"]["configuration"]
        checks = produce(directory, config)
        record = {
            "configuration": config,
            "checks": checks,
            "images": {path.name: image_record(path) for path in sorted(directory.glob("*.png"))},
        }
        dependencies = ("factormodels", "factorlasso", "qis", "numpy", "pandas", "matplotlib", "scipy", "cvxpy")
        manifest = {
            "schema_version": 1,
            "data_kind": "Seeded synthetic HCGL panel",
            "source": source_hashes(registry),
            "python": sys.version.split()[0],
            "dependencies": {name: version(name) for name in dependencies},
            "producers": {"hcgl": record},
        }
        (directory / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        validate_bundle(directory)
        directory.rename(output)


class Locals(Enum):
    """Use the command line for a repository check or a fresh render."""

    CLI = 1


def run_local(local: Locals) -> None:
    """Dispatch the documentation command, leaving the checkout read-only."""
    if local is not Locals.CLI:
        raise ValueError(f"Unknown action: {local}")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="List registered exhibits and check image coverage.")
    action.add_argument("--all", action="store_true", help="Generate the seeded figures.")
    action.add_argument("--verify", action="store_true", help="Check the committed images against the manifest.")
    parser.add_argument("--output-root", type=Path, help="New directory outside the checkout for --all.")
    args = parser.parse_args()
    if args.all != (args.output_root is not None):
        parser.error("--all and --output-root must be used together")
    registry = load_registry()
    if args.list:
        for item in registry["assets"]:
            print(f"{item['path']} <- {item['producer']}.produce ({', '.join(item['documents'])})")
    elif args.all:
        generate(registry, args.output_root)
        print(f"Generated and validated {args.output_root}")
    else:
        validate_bundle(PREVIEWS)
    print(f"PASS: {len(registry['assets'])} exhibits and {len(registry['non_analytics'])} badges")


if __name__ == "__main__":
    run_local(local=Locals.CLI)
