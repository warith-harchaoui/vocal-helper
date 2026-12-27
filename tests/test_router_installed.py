"""The router proposes only a backend that is installed.

``voh.select_diarization`` is exported, so a caller who passes no probe
arguments gets its answer as the truth. Its availability arguments used to
default to ``True``, which made ``select_diarization(live=False, duration_s=45)``
answer ``"nemo"`` on a machine without NeMo: a backend the offline stage would
then fail to load. These tests fake the install through the probe the
library's own ``backend="auto"`` reads (``vocal_helper.diar._installed``), so
they hold on any machine.

Author
------
Warith Harchaoui — https://www.linkedin.com/in/warith-harchaoui/
"""

from __future__ import annotations

import pytest

import vocal_helper as voh


def _install_only(monkeypatch: pytest.MonkeyPatch, *present: str) -> None:
    """Make the backend probe report exactly ``present`` as installed."""
    import vocal_helper.diar as diar

    monkeypatch.setattr(diar, "_installed", lambda backend: backend in present)


def test_short_file_without_nemo_never_routes_to_nemo(monkeypatch: pytest.MonkeyPatch) -> None:
    """45 s, pyannote installed, NeMo absent: the router falls back to pyannote."""
    _install_only(monkeypatch, "pyannote", "sherpa")
    plan = voh.select_diarization(live=False, duration_s=45.0)
    assert plan.backend == "pyannote"
    assert "nemo extra not installed" in plan.reason


def test_short_file_with_neither_torch_backend_routes_to_sherpa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bare install (sherpa only) gets sherpa, the last entry of the router's order."""
    _install_only(monkeypatch, "sherpa")
    assert voh.select_diarization(live=False, duration_s=45.0).backend == "sherpa"
    assert voh.select_diarization(live=False, duration_s=1800.0).backend == "sherpa"


def test_live_without_nemo_routes_to_sherpa(monkeypatch: pytest.MonkeyPatch) -> None:
    """Streaming never names the NeMo embedder when NeMo is absent."""
    _install_only(monkeypatch, "pyannote", "sherpa")
    plan = voh.select_diarization(live=True)
    assert (plan.mode, plan.backend) == ("online", "sherpa")


def test_explicit_probe_arguments_still_win(monkeypatch: pytest.MonkeyPatch) -> None:
    """The CLI and the HTTP surface pass their own probes; those are honoured as given."""
    _install_only(monkeypatch, "sherpa")
    plan = voh.select_diarization(
        live=False, duration_s=45.0, nemo_available=True, pyannote_available=True
    )
    assert plan.backend == "nemo"


def test_installed_short_file_keeps_the_crossover(monkeypatch: pytest.MonkeyPatch) -> None:
    """With NeMo installed, the duration crossover answers as before."""
    _install_only(monkeypatch, "pyannote", "nemo", "sherpa")
    assert voh.select_diarization(live=False, duration_s=45.0).backend == "nemo"
    assert voh.select_diarization(live=False, duration_s=1800.0).backend == "pyannote"
