"""The shipped examples hand the analyst a resolved engine, never a model tag.

``examples/live_mic_to_text.py`` and ``examples/live_url_to_text.py`` used to
pass ``{"model": "gemma3:4b"}`` to :class:`GemmaAnalystStage`, whose only
model input is ``engine=``: ``--llm`` died with a TypeError on both. The model
belongs to best-engine-ai-helper, so a tag written in an example is a bug
twice over.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest

from vocal_helper.llm import GemmaAnalystStage

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LIVE = sorted(EXAMPLES.glob("live_*_to_text.py"))

# An Ollama tag: a family name, a colon, a size or variant ("gemma3:4b").
OLLAMA_TAG = re.compile(r"\b(?:gemma|qwen|llama|mistral|phi)[\w.-]*:[\w.-]+")


def _llm_dict_keys(source: str) -> set[str]:
    """Keys of every dict literal handed to ``PipelineConfig(llm=...)``."""
    keys: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.keyword) or node.arg != "llm":
            continue
        for sub in ast.walk(node.value):
            if isinstance(sub, ast.Dict):
                keys |= {k.value for k in sub.keys if isinstance(k, ast.Constant)}
    return keys


def test_the_live_examples_exist() -> None:
    assert len(LIVE) >= 2, LIVE


@pytest.mark.parametrize("path", LIVE, ids=lambda p: p.name)
def test_the_analyst_config_matches_the_stage(path: Path) -> None:
    keys = _llm_dict_keys(path.read_text(encoding="utf-8"))
    accepted = set(inspect.signature(GemmaAnalystStage.__init__).parameters) - {"self"}
    assert keys, f"{path.name}: no llm=... dict found"
    assert keys <= accepted, f"{path.name}: {sorted(keys - accepted)} not accepted"
    assert "engine" in keys


@pytest.mark.parametrize("path", LIVE, ids=lambda p: p.name)
def test_no_model_tag_is_written_in_an_example(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    assert "--llm-model" not in source
    assert not OLLAMA_TAG.findall(source), OLLAMA_TAG.findall(source)
