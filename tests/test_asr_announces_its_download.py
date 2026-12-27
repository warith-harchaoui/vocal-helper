"""A first transcription says it is downloading, before it goes quiet."""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("pywhispercpp")


def test_a_missing_model_is_announced_and_a_present_one_is_not(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import pywhispercpp.constants as constants

    from vocal_helper import asr

    monkeypatch.setattr(constants, "MODELS_DIR", str(tmp_path))
    with caplog.at_level(logging.WARNING, logger="vocal_helper.asr"):
        asr._announce_first_download("tiny")
    assert "downloading it into" in caplog.text and str(tmp_path) in caplog.text

    caplog.clear()
    from pywhispercpp.utils import _get_model_url

    (tmp_path / _get_model_url(model_name="tiny").rsplit("/", 1)[1]).write_bytes(b"x")
    with caplog.at_level(logging.WARNING, logger="vocal_helper.asr"):
        asr._announce_first_download("tiny")
        asr._announce_first_download("/some/local/ggml.bin")
    assert caplog.text == ""
