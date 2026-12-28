"""Classify images in the README and handbook without importing the numerical stack.

Adapted from FactorLasso/tools/docs_analytics/registry.py, including the image parser
derived from OptimalPortfolios and QuantInvestStrats (Copyright (c) Artur Sepp).
The following notice also covers the adaptations in run.py and validate.py.

MIT License

Copyright (c) 2026 Artur Sepp

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "tools/docs_analytics/registry.json"
PREVIEWS = ROOT / "docs/images"
RAW = "https://raw.githubusercontent.com/ArturSepp/FactorModels/597178f385454c97d03cbab58c2e091de762e6ed/"


def image_references(text: str) -> list[str]:
    """Read Markdown, HTML, MyST and RST image references outside code examples."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(
        r"(?m)^\.\. (?:code-block|code|testcode|testoutput)::[^\n]*\n(?:[ \t]+[^\n]*\n|\n)*",
        "",
        text,
    )
    visible: list[str] = []
    references: list[str] = []
    fence = None
    for line in text.splitlines():
        match = re.match(r"^\s*(`{3,}|~{3,})(.*)$", line)
        if fence:
            if match and match[1][0] == fence[0] and len(match[1]) >= len(fence):
                fence = None
            continue
        if match:
            fence = match[1]
            directive = re.match(r"\{(?:image|figure)\}\s+(\S+)", match[2])
            if directive:
                references.append(directive[1])
            continue
        directive = re.match(
            r"^\s*(?::{3,}\{(?:image|figure)\}|\.\. (?:\|[^|]+\| )?(?:image|figure)::)\s+(\S+)",
            line,
        )
        if directive:
            references.append(directive[1])
        visible.append(line)
    prose = re.sub(r"(`+)[^\n]*?\1", "", "\n".join(visible))
    references += re.findall(r"!\[[^\]]*\]\(\s*<?([^\s)>]+)>?(?:\s+[^)]*)?\)", prose)

    class ImageParser(HTMLParser):
        """Collect HTML image sources, including self-closing tags."""

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            """Append each visible ``img`` source."""
            if tag.lower() == "img" and dict(attrs).get("src"):
                references.append(dict(attrs)["src"])

    ImageParser().feed(prose)
    definitions = {
        key.strip().casefold(): url
        for key, url in re.findall(r"^\s*\[([^\]]+)\]:\s*<?([^\s>]+)>?", prose, flags=re.M)
    }
    for match in re.finditer(r"!\[([^\]]+)\](?:\[([^\]]*)\])?(?!\()", prose):
        label = (match[2] or match[1]).strip().casefold()
        if label not in definitions:
            raise ValueError(f"Unresolved image reference: {label}")
        references.append(definitions[label])
    return references


def displayed_images(root: Path) -> set[tuple[str, str]]:
    """Collect each page and its displayed image targets, normalising the raw GitHub URL."""
    observed = set()
    pages = [root / "README.md"]
    pages.extend(path for path in (root / "docs").rglob("*")
                 if path.suffix in {".md", ".rst"} and "_build" not in path.parts)
    for page in pages:
        document = page.relative_to(root).as_posix()
        for url in image_references(page.read_text(encoding="utf-8")):
            if url.startswith(RAW):
                target = url.removeprefix(RAW)
            elif urlsplit(url).scheme:
                target = url
            else:
                target = (page.parent / unquote(urlsplit(url).path)).resolve().relative_to(root).as_posix()
            observed.add((document, target))
    return observed


def load_registry(root: Path = ROOT) -> dict:
    """Check unique synthetic exhibits, their producer and all displayed images.

    Args:
        root: Repository root or exported documentation source.

    Returns:
        The validated registry, usable before preview generation.

    Raises:
        ValueError: If a path, producer, badge or document disagrees with the registry.
    """
    registry = json.loads((root / REGISTRY.relative_to(ROOT)).read_text(encoding="utf-8"))
    if registry["schema_version"] != 1 or not registry["assets"]:
        raise ValueError("Invalid documentation registry")
    expected = set()
    seen = set()
    for asset in registry["assets"]:
        name = asset["id"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in seen:
            raise ValueError(f"Invalid or duplicate exhibit: {name}")
        seen.add(name)
        if asset["kind"] != "synthetic" or asset["path"] != f"docs/images/{name}.png":
            raise ValueError(f"Invalid preview path: {asset['path']}")
        if asset["producer"] != "hcgl" or not (root / "tools/docs_analytics/hcgl.py").is_file():
            raise ValueError(f"Missing or unknown producer for {name}")
        if not asset["documents"]:
            raise ValueError(f"No document for {name}")
        expected.update((document, asset["path"]) for document in asset["documents"])
    for item in registry["non_analytics"]:
        if item["reason"] != "badge" or urlsplit(item["url"]).scheme != "https":
            raise ValueError(f"Invalid badge: {item}")
        expected.add((item["document"], item["url"]))
    observed = displayed_images(root)
    if observed != expected:
        raise ValueError(f"Unregistered: {sorted(observed - expected)}, absent: {sorted(expected - observed)}")
    return registry
