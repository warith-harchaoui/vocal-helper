"""The wheel carries ``llm.brief.yaml``, which every LLM stage resolves.

The DX review of 2026-12-26 installed vocal-helper 5.1.1 from PyPI:
``resolve_engine()`` failed on every install because the brief was tracked in
git but absent from ``package-data``, so neither the analyst, nor the EOT
classifier, nor any ``--llm`` option worked outside a clone.
"""

from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def test_the_brief_is_declared_as_package_data() -> None:
    text = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[tool.setuptools.package-data]", 1)[1].split("\n[", 1)[0]
    line = re.search(r'^"vocal_helper"\s*=\s*\[(.*)\]', section, re.M)
    assert line and '"llm.brief.yaml"' in line.group(1)
    assert (_ROOT / "vocal_helper" / "llm.brief.yaml").is_file()
