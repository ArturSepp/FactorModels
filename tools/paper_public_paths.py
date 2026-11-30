"""Keep the public paper files, the ignore rules and the public imports in step with one tracked list.

``papers/public_paths.txt`` names every public file under ``papers/``, one per line; every other path
under ``papers/`` is private. This tool renders the generated block of ``.gitignore`` from that list and
finds public Python files that import, or load by file name, a module that is not public.
No network access or Git mutation is performed.

Usage::

    python tools/paper_public_paths.py --check   # exit 1 when .gitignore or a public import disagrees
    python tools/paper_public_paths.py --write   # rewrite the generated .gitignore block from the list
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[1]
LIST_PATH = "papers/public_paths.txt"
BEGIN = "# BEGIN public paper paths: generated from papers/public_paths.txt by tools/paper_public_paths.py --write"
END = "# END public paper paths"
# Released packages the public paper code may import, besides the standard library and listed files.
RELEASED_PACKAGES = frozenset({
    "cvxpy", "factorlasso", "factormodels", "matplotlib", "numpy", "optimalportfolios", "pandas", "pytest",
    "qis", "scipy", "statsmodels",
})
_MODULE_FILE = re.compile(r"(?<![\w*.-])([A-Za-z_][\w-]*)\.py\b")


def read_public_paths(root: Path = ROOT) -> list[str]:
    """Return the listed paths in file order, rejecting folders, patterns, duplicates and paths outside papers/."""
    paths: list[str] = []
    for number, raw in enumerate((root / LIST_PATH).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("/")
        if (parts[0] != "papers" or len(parts) < 2 or line.endswith("/") or any(c in line for c in "*?[]!\\ ")
                or "" in parts or "." in parts or ".." in parts):
            raise ValueError(f"{LIST_PATH}:{number}: not a file path under papers/: {line!r}")
        if line in paths:
            raise ValueError(f"{LIST_PATH}:{number}: duplicate path {line!r}")
        paths.append(line)
    if LIST_PATH not in paths:
        raise ValueError(f"{LIST_PATH} must list itself")
    return paths


def gitignore_block(paths: list[str]) -> list[str]:
    """Return the .gitignore lines that ignore papers/ except the listed files.

    Git cannot re-include a file below an excluded directory, so every directory level on the way to a
    listed file is re-included and its content ignored again; only the listed files are then re-included.
    """
    lines = [BEGIN, "/papers/*"]
    opened = {"papers"}
    for path in sorted(paths):
        parts = path.split("/")
        for depth in range(2, len(parts)):
            directory = "/".join(parts[:depth])
            if directory not in opened:
                lines += [f"!/{directory}/", f"/{directory}/*"]
                opened.add(directory)
        lines.append(f"!/{path}")
    return lines + [END]


def with_block(text: str, block: list[str]) -> str:
    """Return the .gitignore text with its generated block replaced; the markers must appear exactly once."""
    lines = text.splitlines()
    if lines.count(BEGIN) != 1 or lines.count(END) != 1 or lines.index(BEGIN) > lines.index(END):
        raise ValueError("the .gitignore must hold the generated block markers exactly once, in order")
    start, end = lines.index(BEGIN), lines.index(END)
    return "\n".join(lines[:start] + block + lines[end + 1:]) + "\n"


def _local_module(module: str, folders: list[str], public: set[str], root: Path) -> bool | None:
    """Look a module up in the folders in turn: True when listed, False when a private file, None if absent."""
    for folder in folders:
        base = f"{folder}/{module.replace('.', '/')}"
        for candidate in (f"{base}.py", f"{base}/__init__.py"):
            if candidate in public:
                return True
            if (root / candidate).is_file():
                return False
    return None


def _imports(tree: ast.AST, folder: str) -> list[tuple[int, str, str, str]]:
    """Return (line, module, package folder, kind) for every import, including literal dynamic imports.

    Kind is ``absolute``, ``relative`` (resolved in its package folder only), or ``name`` and
    ``relative name``: a name of ``from module import name``, which is a module only when a file of that
    name exists.
    """
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name, folder, "absolute") for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level:
            parts = folder.split("/")
            package = "/".join(parts[: len(parts) - node.level + 1]) if node.level <= len(parts) else ""
            found.append((node.lineno, node.module or "__init__", package, "relative"))
            found += [(node.lineno, ".".join(filter(None, [node.module, alias.name])), package, "relative name")
                      for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            found.append((node.lineno, node.module, folder, "absolute"))
            found += [(node.lineno, f"{node.module}.{alias.name}", folder, "name") for alias in node.names]
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
              and isinstance(node.args[0].value, str)
              and getattr(node.func, "attr", getattr(node.func, "id", None)) in {"import_module", "__import__"}):
            found.append((node.lineno, node.args[0].value, folder, "absolute"))
    return found


def private_imports(root: Path = ROOT, paths: list[str] | None = None) -> list[str]:
    """Return one message per public Python file that imports or names a module file that is not public.

    An import must resolve to the standard library, a released package of ``RELEASED_PACKAGES`` or a listed
    file found from the importing folder upwards. A ``<name>.py`` string, as used for loading by file
    location or in a message, must name a listed file.
    """
    paths = read_public_paths(root) if paths is None else paths
    public = set(paths)
    public_names = {path.rpartition("/")[2] for path in paths if path.endswith(".py")}
    problems = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        folder = path.rpartition("/")[0]
        tree = ast.parse((root / path).read_text(encoding="utf-8-sig"), filename=path)
        for line, module, package, kind in _imports(tree, folder):
            if kind != "absolute" and not package.startswith("papers"):
                problems.append(f"{path}:{line}: relative import above papers/")
                continue
            relative = kind.startswith("relative")
            if not relative and module.partition(".")[0] in sys.stdlib_module_names | RELEASED_PACKAGES:
                continue
            if relative:
                folders = [package]
            else:  # a script's folder and its parents, as the scripts and the replication conftest run them
                parts = folder.split("/")
                folders = ["/".join(parts[:depth]) for depth in range(len(parts), 0, -1)]
            found = _local_module(module, folders, public, root)
            if found is False or (found is None and not kind.endswith("name")):
                problems.append(f"{path}:{line}: imports {module!r}, which is not a listed public file")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for name in _MODULE_FILE.findall(node.value):
                    if f"{name}.py" not in public_names:
                        problems.append(f"{path}:{node.lineno}: names {name + '.py'!r}, which is not a listed file")
    return problems


def main(argv: list[str] | None = None) -> int:
    """Check or rewrite the generated .gitignore block and check the public imports."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="report disagreements and exit 1 when there are any")
    mode.add_argument("--write", action="store_true", help="rewrite the generated .gitignore block")
    args = parser.parse_args(argv)
    paths = read_public_paths()
    gitignore = ROOT / ".gitignore"
    text = gitignore.read_text(encoding="utf-8")
    expected = with_block(text, gitignore_block(paths))
    if args.write:
        if expected != text:
            with open(gitignore, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(expected)
        print(f"{gitignore.name}: generated block holds {len(paths)} listed paths")
        return 0
    problems = [f"{path}: listed but missing" for path in paths if not (ROOT / path).is_file()]
    if expected != text:
        problems.append(".gitignore: generated block differs from papers/public_paths.txt; run --write")
    problems += private_imports(ROOT, paths)
    print("\n".join(problems) if problems else f"{len(paths)} public paper paths agree with .gitignore and imports")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
