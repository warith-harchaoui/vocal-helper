"""The VAD stage loads Silero's ONNX graph, never TorchScript.

torch 2.16 removed ``torch.jit.load``; silero-vad's default loader still calls
it, so every pipeline crashed in ``voh.vad`` on the first frame (CI of
2026-12-19). Here ``torch.jit.load`` is taken away to stand in for that torch.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("silero_vad")


def test_the_vad_model_loads_and_scores_without_torch_jit_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vocal_helper.vad import SileroVADStage

    monkeypatch.delattr(torch.jit, "load", raising=False)
    stage = SileroVADStage()
    stage._ensure_model()
    score = stage._score_window(np.zeros(512, dtype=np.float32))
    assert 0.0 <= score < 0.5
