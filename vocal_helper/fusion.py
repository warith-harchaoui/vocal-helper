"""
vocal_helper.fusion
===================

Putting words and speakers back together.

Both paid modes split the two questions "what was said?" and "who said it?"
between two providers, so something has to join the answers. That is this module,
and in the live mode it is **not optional**: Gladia does not diarize live, so a
live transcript without fusion has no speakers at all.

Extracted from ``notes_helper.live_cloud.fusion`` (same author), widened to cover
the pre-recorded path as well.

Two topologies, one arithmetic
------------------------------
*Live*: the transcriber emits word-level events as it goes, the diarizer emits
speaker boundaries as it goes, and nothing is sorted or complete. Boundaries are
paired into intervals, then each **final** utterance takes the speaker it overlaps
most.

*Pre-recorded*: the transcriber returns whole utterances with its own speaker
labels, and the diarizer returns better ones. Each utterance is **relabelled** by
the diarization segment it overlaps most, which is how a hybrid run gets local
transcription timing with hosted speaker quality.

Either way the operation is the same: attribute an interval to whoever occupies it
most. Doing it by overlap rather than by midpoint matters, because an utterance
that straddles a turn change belongs to whoever held most of it, not to whoever
happened to hold its centre.

An utterance that straddles a turn change is cut
------------------------------------------------
A transcriber closes an utterance on a pause, a diarizer on a change of voice,
and the two rarely agree. Giving a whole utterance to its majority speaker files
the minority speaker's words under the wrong name. So each **word** takes the
speaker it overlaps most, and the utterance is cut where that speaker changes.

Word timings drift by a few hundred milliseconds against the diarizer's clock,
which would flip single words at every boundary. A run shorter than
``MIN_RUN_WORDS`` therefore folds into its longer neighbour before anything is
cut. When nothing is cut, the utterance comes out exactly as it did before word
attribution existed: same speaker, chosen by the overlap of the whole utterance.
:func:`vocal_helper.bench.wder` is the metric that sees the difference, since
DER counts seconds and a misplaced boundary word is a fraction of one.

Only finals are fused
---------------------
Partial transcripts exist for display: they are revised as the model hears more.
Fusing them would put retracted words in the record. The contract is "final wins",
which is also what any downstream report already expects.

An interval still open when fusion runs
---------------------------------------
Live diarization emits a ``start`` long before the matching ``end``: the speaker is
still talking. Such a turn is treated as covering up to ``now`` (by default, the
utterance's own end), which is the streaming equivalent of the pre-recorded path's
whole-file window. Without it, the current speaker would be the one speaker who
never gets credited.

Usage example
-------------
>>> from vocal_helper.diar_cloud import DiarEvent
>>> events = [DiarEvent("start", 0.0, "S0"), DiarEvent("end", 2.0, "S0"),
...           DiarEvent("start", 2.0, "S1")]
>>> [(t.speaker, t.start, t.end) for t in build_speaker_turns(events)]
[('S0', 0.0, 2.0), ('S1', 2.0, None)]
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Any

from vocal_helper.asr_cloud import AsrTranscript
from vocal_helper.cloud_media import speaker_by_overlap
from vocal_helper.diar_cloud import DiarEvent
from vocal_helper.turns import join_words
from vocal_helper.types import CloudUtterance

__all__ = [
    "MIN_RUN_WORDS",
    "SpeakerTurn",
    "build_speaker_turns",
    "fuse_live_transcripts",
    "relabel_utterances",
    "speaker_runs",
]


MIN_RUN_WORDS = 2
"""A speaker run shorter than this, in words, is taken as timing drift and folded
into its longer neighbour rather than cut out as an utterance of its own.

Measured on AMI by ``studies/fusion_word_cut.py``: cutting halves WDER (0.243 to
0.138 at 0.2 s drift). A threshold of 1 wins at most 0.004 more and returns 1.68
rows per utterance instead of 1.41, most of the extra rows one word long."""


@dataclass
class SpeakerTurn:
    """One diarized interval. ``end is None`` while the speaker is still talking."""

    speaker: str
    start: float
    end: float | None = None


def build_speaker_turns(diar_events: list[DiarEvent]) -> list[SpeakerTurn]:
    """Pair ``start`` and ``end`` events into intervals.

    Three defensive rules, because a live stream is not a well-formed document.

    An ``end`` with no open ``start`` for that speaker is ignored: the protocol
    should never emit it, and a malformed or mocked stream must not crash fusion.

    A second ``start`` for a speaker whose turn is still open **closes the stale
    one first**. A real stream keeps labels stable for a whole session, so two
    consecutive ``start`` events for the same speaker mean the first one's ``end``
    was dropped — not that one person is somehow speaking twice at once.

    An ``end`` carrying **no speaker label** closes the only open turn when there
    is exactly one, and is ignored otherwise. The provider does omit the label on
    some end frames, and when a single turn is open there is nothing to guess;
    with several open, guessing would silently attribute speech to the wrong
    person, which is worse than losing a boundary.

    Parameters
    ----------
    diar_events : list of DiarEvent
        Events in arrival order. Events missing a speaker or a timestamp are
        skipped.

    Returns
    -------
    list of SpeakerTurn
        In the order the turns opened. The last turn of each speaker may still be
        open.

    Examples
    --------
    >>> from vocal_helper.diar_cloud import DiarEvent
    >>> turns = build_speaker_turns([DiarEvent("start", 1.0, "A"),
    ...                              DiarEvent("start", 3.0, "A")])
    >>> [(t.start, t.end) for t in turns]
    [(1.0, 3.0), (3.0, None)]
    >>> build_speaker_turns([DiarEvent("end", 1.0, "ghost")])
    []

    Une fin sans étiquette, un seul tour ouvert : il n’y a rien à deviner.

    >>> turns = build_speaker_turns([DiarEvent("start", 0.0, "A"),
    ...                              DiarEvent("end", 2.0, None)])
    >>> [(t.speaker, t.start, t.end) for t in turns]
    [('A', 0.0, 2.0)]

    Deux tours ouverts : on perd la frontière plutôt que de l'attribuer au hasard.

    >>> turns = build_speaker_turns([DiarEvent("start", 0.0, "A"),
    ...                              DiarEvent("start", 1.0, "B"),
    ...                              DiarEvent("end", 2.0, None)])
    >>> [t.end for t in turns]
    [None, None]
    """
    open_turns: dict[str, SpeakerTurn] = {}
    turns: list[SpeakerTurn] = []
    for event in diar_events:
        if event.timestamp is None:
            continue
        if event.speaker is None:
            if event.kind != "end":
                continue  # un début sans étiquette ne peut pas indexer un tour
            still_open = [k for k, t in open_turns.items() if t.end is None]
            if len(still_open) != 1:
                continue
            open_turns.pop(still_open[0]).end = event.timestamp
            continue
        if event.kind == "start":
            stale = open_turns.get(event.speaker)
            if stale is not None and stale.end is None:
                stale.end = event.timestamp
            turn = SpeakerTurn(event.speaker, event.timestamp)
            open_turns[event.speaker] = turn
            turns.append(turn)
        elif event.kind == "end":
            turn = open_turns.pop(event.speaker, None)
            if turn is not None:
                turn.end = event.timestamp
    return turns


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    """Seconds shared by ``[a0, a1)`` and ``[b0, b1)``, or ``0.0`` when disjoint."""
    return max(0.0, min(a1, b1) - max(a0, b0))


def _dominant(turns: list[SpeakerTurn], t0: float, t1: float, open_end: float) -> str | None:
    """The speaker whose turns share most of ``[t0, t1)``, an open turn running to *open_end*."""
    shared: collections.Counter = collections.Counter()
    for turn in turns:
        turn_end = turn.end if turn.end is not None else open_end
        shared[turn.speaker] += _overlap(t0, t1, turn.start, turn_end)
    return shared.most_common(1)[0][0] if shared and max(shared.values()) > 0 else None


def _word_span(t0: float, t1: float) -> tuple[float, float]:
    """A word's interval, widened by a millisecond when the engine stamped it as an instant."""
    return (t0, t1) if t1 > t0 else (t0, t0 + 1e-3)


def speaker_runs(
    labels: list[str | None], *, min_words: int = MIN_RUN_WORDS
) -> list[tuple[str | None, int, int]]:
    """Group per-word speaker labels into runs ``(speaker, start, stop)``.

    A word no turn covers (``None``) takes the label of the word before it, or of
    the first labelled word when it opens the utterance: a gap in the diarization
    is not evidence of a new speaker. A run shorter than *min_words* then folds
    into its longer neighbour (the previous one on a tie), shortest first, until
    every run is long enough or one run is left.

    Parameters
    ----------
    labels : list of str or None
        One label per word, in order.
    min_words : int, keyword-only, optional
        The shortest run kept on its own.

    Returns
    -------
    list of tuple
        ``(speaker, start, stop)`` with ``labels[start:stop]`` the run's words.
        ``[(None, 0, n)]`` when no word has a label, ``[]`` when there are no words.

    Examples
    --------
    >>> speaker_runs(["A", "A", "A", "B", "B", "B"])
    [('A', 0, 3), ('B', 3, 6)]
    >>> speaker_runs(["A", "A", "B", "A", "A"])  # one drifted word does not cut
    [('A', 0, 5)]
    >>> speaker_runs([None, "B", None, "B"])
    [('B', 0, 4)]
    """
    if not labels:
        return []
    first = next((label for label in labels if label is not None), None)
    if first is None:
        return [(None, 0, len(labels))]
    filled: list[str] = []
    for label in labels:
        filled.append(label if label is not None else (filled[-1] if filled else first))

    runs: list[list] = []
    for i, label in enumerate(filled):
        if runs and runs[-1][0] == label:
            runs[-1][2] = i + 1
        else:
            runs.append([label, i, i + 1])

    while len(runs) > 1:
        short = [k for k, (_s, a, b) in enumerate(runs) if b - a < min_words]
        if not short:
            break
        k = min(short, key=lambda k: runs[k][2] - runs[k][1])
        prev_len = runs[k - 1][2] - runs[k - 1][1] if k > 0 else -1
        next_len = runs[k + 1][2] - runs[k + 1][1] if k + 1 < len(runs) else -1
        into = k - 1 if prev_len >= next_len else k + 1
        runs[into][1] = min(runs[into][1], runs[k][1])
        runs[into][2] = max(runs[into][2], runs[k][2])
        del runs[k]
        merged: list[list] = []
        for run in runs:
            if merged and merged[-1][0] == run[0]:
                merged[-1][2] = run[2]
            else:
                merged.append(run)
        runs = merged
    return [(speaker, a, b) for speaker, a, b in runs]


def fuse_live_transcripts(
    transcripts: list[AsrTranscript],
    diar_events: list[DiarEvent],
    *,
    now: float | None = None,
    engine: str = "gladia:solaria-1+pyannoteai:live-1",
    min_words: int = MIN_RUN_WORDS,
) -> list[CloudUtterance]:
    """Label each final live utterance with the speaker it overlaps most, cut at turn changes.

    Parameters
    ----------
    transcripts : list of AsrTranscript
        Everything the transcriber emitted. Partials are ignored.
    diar_events : list of DiarEvent
        Everything the diarizer emitted.
    now : float, keyword-only, optional
        The moment fusion runs, used to close still-open turns. Defaults to each
        utterance's own end.
    engine : str, keyword-only, optional
        Recorded on every utterance, so a record names what produced it.
    min_words : int, keyword-only, optional
        The shortest speaker run cut out as an utterance of its own; see
        :func:`speaker_runs`. A value larger than any utterance turns cutting off.

    Returns
    -------
    list of CloudUtterance
        In transcript order, an utterance cut where its words change speaker.
        ``speaker`` is ``"?"`` when no turn overlapped at all, which is honest: an
        unknown speaker is not speaker zero.

    Examples
    --------
    >>> from vocal_helper.asr_cloud import AsrTranscript, AsrWord
    >>> from vocal_helper.diar_cloud import DiarEvent
    >>> finals = [AsrTranscript("final", [AsrWord("oui", 0.1, 0.5, 0.9)])]
    >>> events = [DiarEvent("start", 0.0, "S0"), DiarEvent("end", 1.0, "S0")]
    >>> out = fuse_live_transcripts(finals, events)
    >>> out[0]["speaker"], out[0]["text"], out[0]["word_confidence"]
    ('S0', 'oui', [0.9])
    >>> fuse_live_transcripts([AsrTranscript("partial", [])], events)
    []

    Deux locuteurs dans un même énoncé final : il est coupé là où la voix change.

    >>> said = [AsrWord(w, t, t + 0.4, 1.0) for w, t in
    ...         [("oui", 0.0), ("tout", 0.5), ("à", 1.0), ("fait", 1.5)]]
    >>> events = [DiarEvent("start", 0.0, "S0"), DiarEvent("end", 0.9, "S0"),
    ...           DiarEvent("start", 0.9, "S1")]
    >>> [(u["speaker"], u["text"]) for u in
    ...  fuse_live_transcripts([AsrTranscript("final", said)], events)]
    [('S0', 'oui tout'), ('S1', 'à fait')]
    """
    turns = build_speaker_turns(diar_events)
    out: list[CloudUtterance] = []

    for transcript in transcripts:
        if transcript.kind != "final" or not transcript.words:
            continue
        open_end = now if now is not None else transcript.words[-1].time_end
        words = transcript.words
        runs = speaker_runs(
            [_dominant(turns, *_word_span(w.time_begin, w.time_end), open_end) for w in words],
            min_words=min_words,
        )
        if len(runs) == 1:
            # Nothing to cut: the whole utterance's overlap decides, as it always has.
            whole = _dominant(turns, words[0].time_begin, words[-1].time_end, open_end)
            runs = [(whole, 0, len(words))]
        for speaker, a, b in runs:
            piece = words[a:b]
            utterance: CloudUtterance = {
                "t0": piece[0].time_begin,
                "t1": piece[-1].time_end,
                "speaker": speaker or "?",
                "text": " ".join(w.word for w in piece),
                "words": [(w.time_begin, w.time_end, w.word) for w in piece],
                "language": None,
                "word_confidence": [w.confidence for w in piece],
                "engine": engine,
            }
            out.append(utterance)
    return out


def relabel_utterances(
    utterances: list[CloudUtterance],
    diar_segments: list[dict[str, Any]],
    *,
    engine: str | None = None,
    min_words: int = MIN_RUN_WORDS,
) -> list[CloudUtterance]:
    """Replace each utterance's speaker with the diarization segment it overlaps most.

    An utterance whose words change speaker is cut there, as in the live fusion.

    This is the pre-recorded fusion, and the whole point of the hybrid mode: keep
    the transcriber's words and timings, take the diarizer's speakers.

    Parameters
    ----------
    utterances : list of CloudUtterance
        From any transcriber, with whatever speakers it guessed.
    diar_segments : list of dict
        From the diarizer, each with ``start``, ``end`` and ``speaker``. Order is
        irrelevant, and segments may genuinely overlap on cross-talk.
    engine : str, keyword-only, optional
        When given, recorded on every utterance, replacing whatever was there.
    min_words : int, keyword-only, optional
        The shortest speaker run cut out as an utterance of its own; see
        :func:`speaker_runs`.

    Returns
    -------
    list of CloudUtterance
        The same utterances, relabelled, and cut where their words change speaker
        (an utterance without ``words`` is never cut). An utterance that overlaps
        no segment keeps its original speaker rather than losing it: a gap in the
        diarization is not evidence about who was talking.

    Examples
    --------
    >>> utts = [{"t0": 0.0, "t1": 1.0, "speaker": "spk_0", "text": "a",
    ...          "words": [(0.0, 1.0, "a")], "language": None}]
    >>> segs = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_01"}]
    >>> relabel_utterances(utts, segs)[0]["speaker"]
    'SPEAKER_01'
    >>> relabel_utterances(utts, [])[0]["speaker"]
    'spk_0'
    """
    out: list[CloudUtterance] = []
    for utterance in utterances:
        words = list(utterance.get("words") or [])
        runs = speaker_runs(
            [speaker_by_overlap(diar_segments, *_word_span(w0, w1)) for w0, w1, _ in words],
            min_words=min_words,
        )
        if len(runs) <= 1:
            # Nothing to cut: the whole utterance's overlap decides, as it always has.
            relabelled: CloudUtterance = dict(utterance)  # type: ignore[assignment]
            speaker = speaker_by_overlap(diar_segments, utterance["t0"], utterance["t1"])
            if speaker is not None:
                relabelled["speaker"] = speaker
            if engine is not None:
                relabelled["engine"] = engine
            out.append(relabelled)
            continue
        confidence = utterance.get("word_confidence")
        aligned = confidence is not None and len(confidence) == len(words)
        for speaker, a, b in runs:
            piece: CloudUtterance = dict(utterance)  # type: ignore[assignment]
            piece["t0"], piece["t1"] = words[a][0], words[b - 1][1]
            piece["words"] = words[a:b]
            piece["text"] = join_words(words[a:b])
            piece["speaker"] = speaker if speaker is not None else utterance["speaker"]
            if aligned:
                piece["word_confidence"] = list(confidence[a:b])
            elif confidence is not None:
                # Not index-aligned with the words, so no slice of it is trustworthy.
                del piece["word_confidence"]
            if engine is not None:
                piece["engine"] = engine
            out.append(piece)
    return out
