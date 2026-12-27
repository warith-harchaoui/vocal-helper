"""The VAD runs Silero's ONNX graph through onnxruntime, without torch.

torch 2.16 removed ``torch.jit.load``, which silero-vad's default loader still
called (CI of 2026-12-19). Since 2026-12-26 the package is gone altogether: it
required torch and torchaudio, 550 MB on a base install the README called
torch-free, for a model this module only ever ran through onnxruntime. The
graph now ships in ``vocal_helper/data``; these tests hold the port to the
original, window for window.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest


def test_scoring_a_window_imports_no_torch() -> None:
    code = (
        "import sys, numpy as np\n"
        "from vocal_helper.vad import SileroVADStage\n"
        "s = SileroVADStage(); s._ensure_model()\n"
        "p = s._score_window(np.zeros(512, dtype=np.float32))\n"
        "print(0.0 <= p < 0.5, 'torch' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert out.stdout.split() == ["True", "False"], out.stderr


def test_the_port_scores_exactly_like_silero_vad() -> None:
    torch = pytest.importorskip("torch")
    silero_vad = pytest.importorskip("silero_vad")
    from vocal_helper.vad import SileroOnnx

    reference, ours = silero_vad.load_silero_vad(onnx=True), SileroOnnx()
    rng = np.random.default_rng(0)
    t = np.arange(512 * 120) / 16000
    # A gated tone in noise: a stream whose state matters from window to window.
    sig = 0.3 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 0.5 * t) > 0)
    sig = (sig + 0.02 * rng.standard_normal(t.size)).astype(np.float32)
    for i in range(120):
        window = sig[i * 512 : (i + 1) * 512]
        expected = float(reference(torch.from_numpy(window), 16000).item())
        assert ours(window) == pytest.approx(expected, abs=1e-6)


def test_a_window_of_the_wrong_size_is_refused() -> None:
    from vocal_helper.vad import SileroOnnx

    with pytest.raises(ValueError, match="512"):
        SileroOnnx()(np.zeros(480, dtype=np.float32))
