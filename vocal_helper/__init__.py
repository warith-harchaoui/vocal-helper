"""
Vocal Helper
============

Producer/consumer pipeline turning a live PCM stream into diarized,
transcribed utterances and (optionally) a rolling LLM summary.

Stages, all stitched by :class:`Pipeline` :

1. **Source**: any async iterator of :class:`PcmFrame`. Three
   shipped : :func:`sources.from_microphone` (live mic via
   ``capture-helper``), :func:`sources.from_wav_file` (replay a
   mono 16 kHz WAV at real-time or burst speed),
   :func:`sources.from_numpy_array` (in-memory PCM, for tests).
2. **VAD**: Silero v5 ONNX on CPU (:class:`SileroVADStage`).
   32 ms windows, ``activity_threshold=0.5``, default
   ``min_silence_ms=300``.
3. **Diarization**: :class:`NemotronOnnxDiar` (Nemotron 3, ONNX, no torch)
   when its graph is in the diarization-engines bundle, else
   :class:`GrowingBufferDiarStage` over :class:`OnlineDiarStage` (per-segment
   embedding, best installed of NeMo TitaNet / pyannote / sherpa, plus
   cosine-distance running-mean clustering at :data:`diar.JOIN_THRESHOLD`).
4. **STT**: ``asr={"engine": "auto"}`` picks Nemotron 3.5 in ONNX
   (:mod:`vocal_helper.nemotron_asr`) when the language is to be discovered,
   :class:`WhisperStage` (pywhispercpp ``large-v3-turbo-q5_0``) as soon as a
   language, a prompt or a whisper model is given; see
   :func:`vocal_helper.pipeline.choose_asr_engine`. Runs in
   :func:`asyncio.to_thread` so the loop is never blocked.
5. **LLM analyst** (optional): :class:`GemmaAnalystStage`. The model is
   resolved by ``best-engine-ai-helper`` from the committed
   ``vocal_helper/llm.brief.yaml`` (via :func:`resolve_engine`) and served
   over Ollama or vLLM ; the stage keeps a rolling summary of everything
   older than ``recent_window_s = 60`` seconds and emits a fresh
   :class:`SummarySnapshot` after every accepted utterance.

Quickstart
----------

>>> import asyncio, vocal_helper as voh
>>>
>>> async def main():
...     pipeline = voh.Pipeline(
...         source=lambda: voh.sources.from_microphone(),
...         config=voh.PipelineConfig(
...             diar={"backend": "pyannote"},
...             llm={"engine": voh.resolve_engine()},
...         ),
...     )
...     async for ev in pipeline.run():
...         if isinstance(ev, dict) and "text" in ev:
...             print(f"[{ev['t0']:.1f}s {ev['speaker']}] {ev['text']}")
...         elif isinstance(ev, dict) and "summary" in ev:
...             print(f"--- summary ---\\n{ev['summary']}")
>>>
>>> asyncio.run(main())

Usage Example
-------------
>>> import asyncio, vocal_helper as voh
>>>
>>> async def main():
...     pipeline = voh.Pipeline(
...         source=lambda: voh.sources.from_wav_file("clip.wav"),
...         config=voh.PipelineConfig(diar={"backend": "pyannote"}),
...     )
...     async for ev in pipeline.run():
...         if "text" in ev:
...             print(ev["text"])
>>>
>>> asyncio.run(main())

Author
------
Warith Harchaoui, Ph.D., https://linkedin.com/in/warith-harchaoui/
"""

from vocal_helper import accel, bench, sources
from vocal_helper.accel import AccelPlan, Hardware, LiveBudget, StageLoad, live_budget
from vocal_helper.asr import WhisperStage, transcribe_pcm, transcribe_pcm_with_language
from vocal_helper.cloud import (
    CloudLivePipeline,
    CloudOfflineConfig,
    CloudOfflinePipeline,
)
from vocal_helper.consistency import ConsistencyReport, speaker_consistency
from vocal_helper.credentials import credential, credentials_status
from vocal_helper.diar import (
    EMBEDDER_BACKENDS,
    OfflineDiarStage,
    OnlineDiarStage,
    make_embedder,
    merge_speakers,
    resolve_sherpa_models,
)
from vocal_helper.exemplar import (
    Exemplar,
    ExemplarClusterer,
    ExemplarPolicy,
)
from vocal_helper.fanout import LOSSLESS, LOSSY, Sink, fanout
from vocal_helper.growing import (
    GrowingBufferDiarStage,
    GrowingBufferPolicy,
    map_by_overlap,
    refresh_times,
)
from vocal_helper.incremental import (
    IncrementalClusterer,
    IncrementalDiarStage,
    IncrementalPolicy,
    WindowFeatures,
    inter_speaker_scale,
    intra_speaker_scale,
    separating_threshold,
)
from vocal_helper.lid import (
    LangRegion,
    RegionVerdict,
    cross_check_regions,
    detect_language,
    detect_language_regions,
    detect_language_regions_fast,
    detect_language_speechbrain,
    language_posterior_curve,
)
from vocal_helper.live_metrics import LiveMetrics
from vocal_helper.llm import GemmaAnalystStage
from vocal_helper.nemotron import (
    NemotronOnnxDiar,
    NemotronSchedule,
)
from vocal_helper.pipeline import (
    OfflinePipeline,
    OfflinePipelineConfig,
    Pipeline,
    PipelineConfig,
    resolve_engine,
)
from vocal_helper.rediar import (
    LabelRevision,
    PeriodicOfflineDiarStage,
    RediarPolicy,
    SpeakerReference,
    read_back_identities,
)
from vocal_helper.router import BackendPlan, select_diarization
from vocal_helper.turns import consolidate, join_words
from vocal_helper.types import (
    CloudUtterance,
    DiarizedSegment,
    PcmFrame,
    SummarySnapshot,
    Utterance,
    VoicedSegment,
)
from vocal_helper.vad import SileroVADStage

# Optional companion modules — the semantic end-of-turn detector, its
# benchmark helpers, and the parallel-pipelines primitive all ship in this
# package and are fully functional. They are imported best-effort anyway so
# the base package stays importable in a slimmed-down install that trims these
# surfaces (or one where an optional dependency they touch is absent); a
# missing module degrades to ``None`` rather than breaking ``import
# vocal_helper``.
try:
    from vocal_helper.eot import SemanticEOTStage  # type: ignore[assignment]
except Exception:  # pragma: no cover — optional
    SemanticEOTStage = None  # type: ignore[assignment, misc]

try:
    from vocal_helper.eot_bench import (  # type: ignore[assignment]
        EOTPair,
        false_cutoff_rate,
        hang_rate,
    )
    from vocal_helper.eot_bench import score as eot_score  # type: ignore[assignment]
except Exception:  # pragma: no cover — optional
    EOTPair = None  # type: ignore[assignment, misc]
    false_cutoff_rate = None  # type: ignore[assignment]
    hang_rate = None  # type: ignore[assignment]
    eot_score = None  # type: ignore[assignment]

try:
    from vocal_helper.parallel_pipelines import (  # type: ignore[assignment]
        run_parallel_async,
        run_parallel_sync,
    )
except Exception:  # pragma: no cover — optional
    run_parallel_async = None  # type: ignore[assignment]
    run_parallel_sync = None  # type: ignore[assignment]

__all__ = [
    "sources",
    # Scoring: WER, term error rate, cpWER (words and speaker priced together) and WDER
    # (words filed under the wrong speaker).
    "bench",
    "Pipeline",
    "PipelineConfig",
    "OfflinePipeline",
    "OfflinePipelineConfig",
    "resolve_engine",
    "SileroVADStage",
    "OnlineDiarStage",
    "OfflineDiarStage",
    # Speaker embedding — the public way in, so consumers stop importing private names.
    "EMBEDDER_BACKENDS",
    "make_embedder",
    # Repair an over-estimated speaker count with voiceprints — the failure every
    # diarizer we measure actually has (see diar.MERGE_LINKAGE).
    "merge_speakers",
    "resolve_sherpa_models",
    "SemanticEOTStage",
    "WhisperStage",
    # Backend router — the study-grounded "aiguilleur".
    "BackendPlan",
    "select_diarization",
    # Spoken-language diarization (see vocal_helper.lid).
    "LangRegion",
    "RegionVerdict",
    "cross_check_regions",
    "detect_language",
    "detect_language_regions",
    "detect_language_regions_fast",
    "detect_language_speechbrain",
    "language_posterior_curve",
    "GemmaAnalystStage",
    # Live measurement: latency, flicker, queue waits — the online counterpart of WER/DER.
    "LiveMetrics",
    # Producer/consumer fan-out: one producer, several consumers, explicit backpressure.
    "fanout",
    "Sink",
    "LOSSLESS",
    "LOSSY",
    # LiveKit-inspired EOT eval + Pipecat-inspired parallel primitive
    "EOTPair",
    "eot_score",
    "false_cutoff_rate",
    "hang_rate",
    "run_parallel_sync",
    "run_parallel_async",
    "PcmFrame",
    "VoicedSegment",
    "DiarizedSegment",
    "Utterance",
    "CloudUtterance",
    "SummarySnapshot",
    "transcribe_pcm",
    "transcribe_pcm_with_language",
    # The two PAID modes, siblings of Pipeline / OfflinePipeline above. Named rather
    # than selected by string: a billed mode must not be reachable through a typo.
    # No automatic failover exists between the free and paid columns.
    "CloudOfflinePipeline",
    "CloudOfflineConfig",
    "CloudLivePipeline",
    "credential",
    "credentials_status",
    # Raw engine output is not a readable transcript. `consolidate` is the explicit
    # step between the two, kept separate because its thresholds are editorial
    # decisions a library has no business making silently for a caller.
    "consolidate",
    "join_words",
    # Acceleration: what this machine can run, and whether a given placement of the
    # stages holds a live stream. Stage real-time factors are NOT additive — see
    # `live_budget` — and getting that wrong hides the real problem, which is never
    # the total but always one saturated compute unit.
    "accel",
    "AccelPlan",
    "Hardware",
    "LiveBudget",
    "StageLoad",
    "live_budget",
    # Offline-quality diarization on a live stream, at a bounded cost. The identity
    # strategy is ported from the native block-wise diarizer: a per-speaker primer
    # separated by harvested room tone, and identity recovered by READ-BACK rather
    # than by matching — exact, and needing no embeddings of our own.
    # Constrained incremental clustering, written here rather than imported —
    # inspired by diart. Its three guards (injectivity via Hungarian,
    # rho_update, delta_new) are what the greedy nearest-centroid online stage
    # lacks ; the segmenter and embedder stay the caller's choice.
    "IncrementalPolicy",
    "IncrementalClusterer",
    # The same contract WITHOUT a centroid : a speaker is a bounded set of
    # exemplars and similarity is the distance to its BEST POINT, never to a
    # mean. A mean is a point, and a point cannot represent a spread — which is
    # what a voice near and far from the mic actually is. It also makes a global
    # merge definable, the one lever left against residual over-segmentation.
    "ExemplarPolicy",
    "ExemplarClusterer",
    "Exemplar",
    # End-to-end streaming diarization, torch-free : the ONNX graph ships in the
    # weights bundle and runs on onnxruntime, already a core dependency. It keeps
    # its own arrival-ordered speaker cache, so identity is LEARNED rather than
    # arbitrated by a cosine threshold — which is why four threshold
    # parameterisations failed before this. Measured 0.089 error with 0.000
    # speaker confusion where the offline engine gives 0.299.
    "NemotronOnnxDiar",
    "NemotronSchedule",
    # Offline quality, live : re-diarize the WHOLE buffer periodically and keep
    # labels stable across passes by overlap assignment. On AMI dev-slice the
    # final answer equals the full-file one to the third decimal — 0.176 median
    # — where the shipped greedy online stage gives 0.369 with 65 labels for
    # four speakers. What it costs is freshness, not quality, and the revisions
    # say so out loud.
    "GrowingBufferPolicy",
    "GrowingBufferDiarStage",
    "map_by_overlap",
    "refresh_times",
    "IncrementalDiarStage",
    # Extraction and clustering are split so a threshold sweep replays cached
    # windows instead of re-running the models — seconds instead of hours.
    "WindowFeatures",
    # An absolute cosine threshold does not transfer between recordings — room
    # and mic distance change the scale of the distances themselves. Two local
    # speakers in one window are different people by construction, so their
    # median distance calibrates the threshold per recording, for free.
    "inter_speaker_scale",
    # Its counterpart, just as free : adjacent windows overlap, so a speaker
    # talking across the seam is embedded twice. What decides a merge is the gap
    # between the two scales, which is why no constant threshold transferred.
    "intra_speaker_scale",
    "separating_threshold",
    "RediarPolicy",
    "PeriodicOfflineDiarStage",
    "LabelRevision",
    "SpeakerReference",
    "read_back_identities",
    # Identity quality, independent of boundary quality — and the error rate does
    # not measure it. Reconciled by the Hungarian assignment, like the error rate.
    "speaker_consistency",
    "ConsistencyReport",
]

__author__ = "Warith Harchaoui, Ph.D."
__email__ = "warithmetics@deraison.ai"
__version__ = "5.0.2"
