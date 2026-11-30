"""Nemotron 3.5 ASR en flux : mots datés, écoute continue, branchement dans la pipeline.

Le reconnaisseur est simulé : il reproduit ce que sherpa-onnx fait, mesuré sur
AMI — des jetons datés depuis ``start_time``, et après une fin d'énoncé un
``reset`` qui repart de l'instant courant. Le vrai modèle n'est essayé que si
``$VH_NEMOTRON_STREAM_MODEL`` le désigne.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vocal_helper import nemotron_stream as ns
from vocal_helper.nemotron_stream import Listener, NemotronStreamStage, tokens_to_words

SR = 16000


class FakeRecognizer:
    """Un mot par seconde d'audio entendue, ``w<k>`` à l'instant ``k`` ; fin d'énoncé toutes les 4 s."""

    def __init__(self) -> None:
        self.resets = 0

    def create_stream(self) -> SimpleNamespace:
        return SimpleNamespace(fed=0, start=0.0, set_option=lambda *a: None, done=False)

    def is_ready(self, stream: SimpleNamespace) -> bool:
        return False

    def decode_stream(self, stream: SimpleNamespace) -> None:  # pragma: no cover - jamais prêt
        pass

    def is_endpoint(self, stream: SimpleNamespace) -> bool:
        return stream.fed / SR - stream.start >= 4.0

    def reset(self, stream: SimpleNamespace) -> None:
        self.resets += 1
        stream.start = stream.fed / SR

    def get_result_all(self, stream: SimpleNamespace) -> SimpleNamespace:
        heard = stream.fed / SR - ns.LOOKAHEAD_S
        ks = [k for k in range(int(stream.start), int(heard) + 1) if stream.start <= k < heard]
        return SimpleNamespace(
            tokens=[f" w{k}" for k in ks],
            timestamps=[k - stream.start for k in ks],
            start_time=stream.start,
        )


def _accept(stream: SimpleNamespace, rate: int, pcm: np.ndarray) -> None:
    stream.fed += pcm.shape[0]


class FakeAsr:
    def __init__(self) -> None:
        self.recognizer = FakeRecognizer()

    def _load(self) -> FakeRecognizer:
        return self.recognizer


@pytest.fixture
def fake_asr(monkeypatch: pytest.MonkeyPatch) -> FakeAsr:
    asr = FakeAsr()
    original = asr.recognizer.create_stream

    def create_stream() -> SimpleNamespace:
        stream = original()
        stream.accept_waveform = lambda rate, pcm: _accept(stream, rate, pcm)
        stream.input_finished = lambda: None
        return stream

    asr.recognizer.create_stream = create_stream  # type: ignore[method-assign]
    return asr


def _frames(seconds: float, *, t0: float = 0.0, step_s: float = 0.02):
    n = int(round(seconds / step_s))
    for i in range(n):
        yield {
            "t0": t0 + i * step_s,
            "sample_rate": SR,
            "pcm": np.zeros(int(step_s * SR), np.float32),
        }


def test_pieces_become_words_and_a_space_opens_one() -> None:
    words = tokens_to_words(["▁Bon", "jour", " à", " vous"], [0.0, 0.16, 0.4, 0.56], 1.0)
    assert [w.text for w in words] == ["Bonjour", "à", "vous"]
    assert words[0].end_s == pytest.approx(0.24)  # une trame après son dernier jeton
    assert words[-1].end_s == pytest.approx(0.64)


def test_listener_keeps_absolute_time_across_resets(fake_asr: FakeAsr) -> None:
    listener = Listener(fake_asr)  # type: ignore[arg-type]
    for frame in _frames(10.0, t0=100.0):
        listener.feed(frame)
    listener.finish()
    assert fake_asr.recognizer.resets >= 2
    words = listener.take(100.0, 110.0)
    assert [w.text for w in words] == [f"w{k}" for k in range(10)]
    assert words[5].start_s == pytest.approx(105.0)


def test_each_segment_gets_its_words_once_and_gaps_go_to_nobody(fake_asr: FakeAsr) -> None:
    listener = Listener(fake_asr)  # type: ignore[arg-type]
    for frame in _frames(12.0):
        listener.feed(frame)
    listener.finish()
    first = listener.take(0.8, 3.2)
    second = listener.take(6.8, 9.2)
    again = listener.take(0.0, 9.2)
    assert [w.text for w in first] == ["w1", "w2", "w3"]
    assert [w.text for w in second] == ["w7", "w8", "w9"]  # w4..w6 : silence pour le VAD
    assert again == []


def test_lost_frames_are_filled_so_the_clock_stays_on_the_source(fake_asr: FakeAsr) -> None:
    listener = Listener(fake_asr)  # type: ignore[arg-type]
    for frame in _frames(2.0):
        listener.feed(frame)
    for frame in _frames(4.0, t0=5.0):  # trois secondes de trames perdues
        listener.feed(frame)
    listener.finish()
    words = listener.take(7.5, 8.5)
    assert [w.text for w in words] == ["w8"]
    assert words[0].start_s == pytest.approx(8.0)


def test_heard_s_lags_by_the_lookahead_and_opens_at_the_end(fake_asr: FakeAsr) -> None:
    listener = Listener(fake_asr)  # type: ignore[arg-type]
    assert listener.heard_s == float("-inf")
    for frame in _frames(3.0, t0=1.0):
        listener.feed(frame)
    assert listener.heard_s == pytest.approx(4.0 - ns.LOOKAHEAD_S)
    listener.finish()
    assert listener.heard_s == float("inf")


def test_run_live_hears_the_stream_and_labels_each_segment(fake_asr: FakeAsr) -> None:
    stage = NemotronStreamStage(settle_s=1.0)
    stage._asr = fake_asr  # type: ignore[assignment]

    async def go() -> list[dict]:
        pcm: asyncio.Queue = asyncio.Queue()
        inbox: asyncio.Queue = asyncio.Queue()
        outbox: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(stage.run_live(pcm, inbox, outbox))
        for frame in _frames(8.0):
            await pcm.put(frame)
        await inbox.put({"t0": 0.8, "t1": 3.2, "speaker": "S0", "sample_rate": SR, "pcm": None})
        await inbox.put({"t0": 4.8, "t1": 7.2, "speaker": "S1", "sample_rate": SR, "pcm": None})
        await pcm.put(None)
        await inbox.put(None)
        await task
        out = []
        while (item := outbox.get_nowait()) is not None:
            out.append(item)
        return out

    out = asyncio.run(go())
    assert [(u["speaker"], u["text"]) for u in out] == [("S0", "w1 w2 w3"), ("S1", "w5 w6 w7")]
    start, end, text = out[0]["words"][0]
    assert (text, start, end) == ("w1", pytest.approx(1.0), pytest.approx(1.08))


def test_run_live_does_not_wait_forever_on_a_stalled_stream(fake_asr: FakeAsr) -> None:
    stage = NemotronStreamStage(settle_s=0.05)
    stage._asr = fake_asr  # type: ignore[assignment]

    async def go() -> dict:
        pcm: asyncio.Queue = asyncio.Queue()
        inbox: asyncio.Queue = asyncio.Queue()
        outbox: asyncio.Queue = asyncio.Queue()
        task = asyncio.create_task(stage.run_live(pcm, inbox, outbox))
        for frame in _frames(2.0):
            await pcm.put(frame)
        await inbox.put({"t0": 0.0, "t1": 30.0, "speaker": "S0", "sample_rate": SR, "pcm": None})
        utterance = await asyncio.wait_for(outbox.get(), timeout=5.0)
        await pcm.put(None)
        await inbox.put(None)
        await task
        return utterance

    assert asyncio.run(go())["text"] == "w0 w1"


def test_the_live_pipeline_tees_pcm_to_a_stage_that_hears_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Un étage ASR qui expose ``run_live`` reçoit tout le PCM, avant le VAD."""
    import vocal_helper.pipeline as pipeline

    heard: list[float] = []

    class Hearing:
        async def run_live(self, pcm, inbox, outbox) -> None:  # noqa: ANN001
            while (frame := await pcm.get()) is not None:
                heard.append(frame["t0"])
            while await inbox.get() is not None:
                pass
            await outbox.put(None)

    monkeypatch.setattr(pipeline, "_asr_stage", lambda config, **_: Hearing())

    async def source():
        for frame in _frames(1.0):
            yield frame

    p = pipeline.Pipeline(source=source, config=pipeline.PipelineConfig(growing=None))

    async def go() -> None:
        async for _ in p.run():
            pass

    asyncio.run(go())
    assert len(heard) == 50 and heard[0] == 0.0


@pytest.mark.skipif(not os.environ.get(ns.MODEL_ENV), reason=f"${ns.MODEL_ENV} non défini")
def test_real_model_transcribes_its_own_french_sample() -> None:
    import soundfile as sf

    folder = Path(os.environ[ns.MODEL_ENV])
    audio, sr = sf.read(folder / "test_wavs" / "fr.wav", dtype="float32")
    if sr != SR:
        from scipy.signal import resample_poly

        audio = resample_poly(audio, SR, sr).astype(np.float32)
    out = ns.NemotronStreamAsr(folder).transcribe(audio, SR)
    assert len(out.words) > 3
    assert all(a.start_s <= b.start_s for a, b in zip(out.words, out.words[1:], strict=False))
