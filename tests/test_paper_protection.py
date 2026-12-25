"""Private paper workspaces stay outside the public Git index; only the listed public files may enter it.

``papers/public_paths.txt`` is the one list of public paper files. The generated block of ``.gitignore``,
the allow-list below and the import check all read it through ``tools/paper_public_paths.py``.
"""

from pathlib import Path
import hashlib
import importlib.util
import json
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fm_paper_public_paths", ROOT / "tools/paper_public_paths.py")
paper_paths = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(paper_paths)

# Private paths that must stay ignored whether or not they exist in this checkout.
PRIVATE_SAMPLES = (
    "projects/policy_probe/run.py",
    "papers/new_workspace_file.md",
    "papers/achievable_sharpe_faj_2026/replication/run_any.py",
    "papers/cma_data/README.md",
    "papers/cma_data/snapshots/any_tag/assets.csv",
    "papers/cma_data/snapshots/any_tag/factor_navs.csv",
    "papers/cma_data/_local_extract_from_prod.py",
    "papers/matf_cma_jpm_2026/README.md",
    "papers/matf_cma_jpm_2026/paper/matf_cma_paper.tex",
    "papers/matf_cma_jpm_2026/paper/figures/exhibit_provider_saa.tex",
    "papers/matf_cma_jpm_2026/replication/RUNBOOK.md",
    "papers/matf_cma_jpm_2026/replication/export_public_gls_inputs.py",
    "papers/matf_cma_jpm_2026/replication/bootstrap_panel_audits.json",
    "papers/matf_cma_jpm_2026/replication/data/local/providers.csv",
    "papers/matf_cma_jpm_2026/replication/data/public/matf_cma_2026/providers.csv",
    "papers/matf_cma_jpm_2026/replication/evidence/any_run/receipt.json",
    "papers/matf_cma_jpm_2026/replication/figures/manuscript_metrics.json",
    "papers/matf_cma_jpm_2026/replication/expected/new_table.csv",
    "papers/matf_cma_jpm_2026/replication/tests/test_snapshot_parity.py",
)


def _require_checkout() -> None:
    if not (ROOT / ".git").exists() or shutil.which("git") is None:
        pytest.skip("source archive without Git metadata; artifact exclusions are checked at build time")


def _git(*args: str, stdin: bytes | None = None, check: bool = True) -> list[str]:
    """Run a read-only Git query and return its NUL-delimited output paths."""
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(ROOT), *args], input=stdin, check=check, capture_output=True,
    )
    return [path.decode("utf-8") for path in result.stdout.split(b"\0") if path]


def test_only_listed_paper_files_are_tracked():
    """Check NUL-delimited index paths in normal checkouts and linked worktrees against the list."""
    _require_checkout()
    tracked = set(_git("ls-files", "-z", "--", "papers", "projects"))
    listed = set(paper_paths.read_public_paths(ROOT))
    assert tracked <= listed, sorted(tracked - listed)


def test_every_listed_paper_file_exists():
    _require_checkout()
    missing = [path for path in paper_paths.read_public_paths(ROOT) if not (ROOT / path).is_file()]
    assert not missing, missing


def test_gitignore_block_is_generated_from_the_list():
    _require_checkout()
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    expected = paper_paths.with_block(text, paper_paths.gitignore_block(paper_paths.read_public_paths(ROOT)))
    assert text == expected, "run: python tools/paper_public_paths.py --write"


def test_gitignore_reincludes_only_the_listed_files():
    """Ask Git itself, ignoring the index, so the rule holds before and after the files are committed."""
    _require_checkout()
    listed = paper_paths.read_public_paths(ROOT)
    queried = list(listed) + list(PRIVATE_SAMPLES)
    ignored = set(_git("check-ignore", "--no-index", "--stdin", "-z", stdin="\0".join(queried).encode("utf-8"),
                       check=False))
    assert not ignored.intersection(listed), sorted(ignored.intersection(listed))
    assert ignored >= set(PRIVATE_SAMPLES), sorted(set(PRIVATE_SAMPLES) - ignored)


def test_public_paper_files_import_no_private_module():
    _require_checkout()
    assert paper_paths.private_imports(ROOT) == []


def test_hash_verified_public_data_keeps_its_bytes():
    """The loader checks the snapshot against its manifest hashes, so Git must not convert line endings."""
    _require_checkout()
    snapshot = "papers/matf_cma_jpm_2026/replication/data/public/matf_cma_2026"
    manifest = json.loads((ROOT / snapshot / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, digest in manifest["file_sha256"].items():
        assert hashlib.sha256((ROOT / snapshot / name).read_bytes()).hexdigest() == digest, name
    exact = [path for path in paper_paths.read_public_paths(ROOT) if path.startswith(f"{snapshot}/")
             or (path.startswith("papers/matf_cma_jpm_2026/replication/expected/") and path.endswith(".csv"))]
    exact.append("papers/matf_cma_jpm_2026/replication/data/public/currency_conversion_2026.csv")
    fields = subprocess.run(["git", "--no-optional-locks", "-C", str(ROOT), "check-attr", "-z", "text", "--", *exact],
                            check=True, capture_output=True).stdout.split(b"\0")
    text = {fields[i].decode("utf-8"): fields[i + 2].decode("utf-8") for i in range(0, len(fields) - 2, 3)}
    assert text == dict.fromkeys(exact, "unset")


def test_list_rejects_folders_and_patterns(tmp_path):
    (tmp_path / "papers").mkdir()
    for bad in ("papers/replication/", "papers/*.py", "papers/../src/x.py", "src/x.py"):
        (tmp_path / "papers/public_paths.txt").write_text(f"papers/public_paths.txt\n{bad}\n", encoding="utf-8")
        with pytest.raises(ValueError):
            paper_paths.read_public_paths(tmp_path)


def test_gitignore_block_reopens_each_directory_level():
    block = paper_paths.gitignore_block(["papers/public_paths.txt", "papers/a/b/c.py"])
    assert block[1:-1] == ["/papers/*", "!/papers/a/", "/papers/a/*", "!/papers/a/b/", "/papers/a/b/*",
                           "!/papers/a/b/c.py", "!/papers/public_paths.txt"]


def test_import_check_flags_a_private_module(tmp_path):
    folder = tmp_path / "papers/study"
    folder.mkdir(parents=True)
    (folder / "public_script.py").write_text(
        "import json\nimport pandas as pd\nfrom helper import x\nimport private_module\n"
        "PATH = 'private_runner.py'\n", encoding="utf-8")
    (folder / "helper.py").write_text("x = 1\n", encoding="utf-8")
    (folder / "private_module.py").write_text("", encoding="utf-8")
    listed = ["papers/public_paths.txt", "papers/study/public_script.py", "papers/study/helper.py"]
    problems = paper_paths.private_imports(tmp_path, listed)
    assert problems == [
        "papers/study/public_script.py:4: imports 'private_module', which is not a listed public file",
        "papers/study/public_script.py:5: names 'private_runner.py', which is not a listed file",
    ]
