"""The hardware probe reads the machine, not the interpreter.

Two ways it used to misread a host. ``hw.physicalcpu`` exists only on macOS, so
Linux and Windows always fell back to half the logical count. ``platform.machine()``
says ``x86_64`` under Rosetta, so a translated Python took an Apple Silicon Mac
for an Intel one.
"""

from __future__ import annotations

import os_helper as osh
import pytest

from vocal_helper import accel


@pytest.fixture(autouse=True)
def _fresh_probe():
    """``probe`` is cached per process; each test needs its own answer."""
    accel.probe.cache_clear()
    yield
    accel.probe.cache_clear()


def test_the_thread_count_off_macos_is_the_physical_core_count(monkeypatch) -> None:
    """No ``sysctl`` answers on Linux: the physical count still comes through."""
    monkeypatch.setattr(accel, "_sysctl", lambda name: None)
    monkeypatch.setattr(osh, "cpu_count_physical", lambda: 6)
    monkeypatch.setattr(accel.os, "cpu_count", lambda: 24)

    assert accel._performance_threads(apple_silicon=False) == 6


def test_a_python_under_rosetta_still_sees_apple_silicon(monkeypatch) -> None:
    """The interpreter reports x86_64; the hardware is still Apple Silicon."""
    monkeypatch.setattr(accel.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(accel.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(osh, "apple_silicon", lambda: True)
    monkeypatch.setattr(accel, "_sysctl", lambda name: 4)

    assert accel.probe().apple_silicon is True
