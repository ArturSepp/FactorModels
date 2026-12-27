"""Check the registered documentation previews without rerunning the fits."""
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("command", ["--list", "--verify"])
def test_documentation_exhibits(command):
    """Both offline checks must account for the complete synthetic exhibit set."""
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "tools.docs_analytics.run", command],
        cwd=root, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 exhibits" in result.stdout
    if command == "--list":
        for name in ("hcgl_variance_split", "snapshot_factor_correlations", "snapshot_clusters", "snapshot_loadings"):
            assert f"docs/images/{name}.png" in result.stdout
