"""Verify PNG files and the manifest, adapted from FactorLasso under MIT.

Copyright (c) 2026 Artur Sepp. See registry.py for the permission notice.
"""

import hashlib
import json
from pathlib import Path
import struct

from tools.docs_analytics.registry import ROOT, load_registry

MANIFEST = "analytics_manifest.json"


def image_record(path: Path) -> dict:
    """Read PNG dimensions and hash the exact rendered bytes."""
    data = path.read_bytes()
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG: {path.name}")
    width, height = struct.unpack(">II", data[16:24])
    if width < 600 or height < 300:
        raise ValueError(f"Undersized PNG: {path.name}")
    return {"sha256": hashlib.sha256(data).hexdigest(), "width": width, "height": height}


def source_hashes(registry: dict) -> dict[str, str]:
    """Record the producer and its example with portable line endings."""
    files = ["tools/docs_analytics/hcgl.py", "tools/docs_analytics/registry.json",
             *registry["producers"]["hcgl"]["fixture_files"]]
    return {name: hashlib.sha256((ROOT / name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in files}


def validate_bundle(directory: Path) -> None:
    """Check the registry, source, numerical checks and preview files without fitting.

    Args:
        directory: Committed images or a freshly generated preview directory.

    Raises:
        ValueError: If the manifest, producer, checks or PNG files disagree.
    """
    registry = load_registry()
    manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1 or manifest["source"] != source_hashes(registry):
        raise ValueError("The manifest does not describe the current producer and inputs")
    if manifest["producers"].keys() != registry["producers"].keys():
        raise ValueError("Manifest and registry name different producers")
    expected = {MANIFEST}
    for producer, spec in registry["producers"].items():
        record = manifest["producers"][producer]
        if record["configuration"] != spec["configuration"]:
            raise ValueError(f"{producer}: configuration changed")
        if not record["checks"] or not all(value is True for value in record["checks"].values()):
            raise ValueError(f"{producer}: missing or failed numerical checks")
        names = {Path(item["path"]).name for item in registry["assets"] if item["producer"] == producer}
        if set(record["images"]) != names:
            raise ValueError(f"{producer}: wrong image inventory")
        for name in names:
            if image_record(directory / name) != record["images"][name]:
                raise ValueError(f"Preview differs from the manifest: {name}")
        expected.update(names)
    present = {path.name for path in directory.iterdir()}
    if present != expected:
        raise ValueError(f"Unexpected or missing preview files: {sorted(present ^ expected)}")
