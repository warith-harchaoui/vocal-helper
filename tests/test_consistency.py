"""``speaker_consistency`` honours ``min_share``, which it documented and ignored."""

from __future__ import annotations

from vocal_helper.consistency import speaker_consistency

# Alice speaks 10 s; the diarizer gives her last 0.2 s (2 %) to a second label.
REFERENCE = [(0.0, 10.0, "alice")]
SPILL = [(0.0, 9.8, "S0"), (9.8, 10.0, "S1")]


def test_default_counts_the_spill():
    """The strict reading: the spill label is an unowned cluster."""
    report = speaker_consistency(REFERENCE, SPILL)
    assert report.collision["S1"] == 1.0
    assert abs(report.drift["alice"] - 0.02) < 1e-9


def test_min_share_drops_the_spill():
    """Below ``min_share`` of a speaker's time, a label is spill, not an identity."""
    report = speaker_consistency(REFERENCE, SPILL, min_share=0.05)
    assert "S1" not in report.collision
    assert report.drift["alice"] == 0.0
    assert report.worst_collision == 0.0


def test_min_share_keeps_a_real_split():
    """A label holding more than ``min_share`` stays: that is a genuine split."""
    split = [(0.0, 5.0, "S0"), (5.0, 10.0, "S1")]
    report = speaker_consistency(REFERENCE, split, min_share=0.05)
    assert report.collision["S1"] == 1.0
    assert report.drift["alice"] == 0.5
