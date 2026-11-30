"""Parakeet TDT v3 et Nemotron 3.5 en flux, par sherpa-onnx : hors ligne et en direct.

Pourquoi cette mesure
---------------------
Le classement public (Open ASR Leaderboard v1.17.0, 2026-11-26) désigne deux
modèles ouverts de 0,6 Md que sherpa-onnx, déjà une dépendance du paquet, sait
faire tourner sans torch, et que la caisse Rust peut atteindre par la même voie :

- ``nvidia/parakeet-tdt-0.6b-v3`` (CC-BY-4.0) : transducteur TDT, 25 langues
  européennes, WER 5,40 en français et 7,04 en anglais, horodatage par jeton ;
- ``nvidia/nemotron-3.5-asr-streaming-0.6b`` : transducteur **en flux** à cache
  (FastConformer), langue découverte par une invite, morceaux de 80 ms à 1,12 s.
  La fiche donne FLEURS français 9,03 à 1,12 s et 10,97 à 80 ms ; le classement
  9,41 en français. Moins juste que les modèles hors ligne, mais c'est le seul
  des deux régimes qui ne dépende pas des silences : en direct, la pipeline
  attend que Silero ferme un segment, et à la télévision cela faisait 56 à 60 s
  (``asr_live_whisper_vs_nemotron.py``).

Ces chiffres publics sont pris la langue donnée (le classement l'impose depuis
2026-07-31). Ici elle ne l'est jamais : c'est le cas de la pipeline.

Moteurs
-------
- ``parakeet`` : hors ligne, segments Silero regroupés en fenêtres de 30 s,
  comme ``asr_rumble_flash.py`` ; en direct, chaque segment seul ;
- ``nemotron35-stream`` : le fichier entier poussé par morceaux de 0,56 s comme
  un micro le ferait, langue ``auto`` ; hors ligne c'est le même calcul.

Délai en flux, mesuré au jeton : un morceau est poussé à l'instant où son audio
se termine ; s'il reste du calcul en retard, il s'ajoute. Un jeton est émis
quand le décodage qui le produit finit ; son délai est cet instant moins la fin
de son audio (horodatage du jeton + 80 ms). Pour les segments, la formule de
``asr_live_whisper_vs_nemotron.py`` (demi-segment + 300 ms de silence + calcul).

Le RTF de Nemotron CTC int8 (le défaut actuel) est pris sur le même fichier dans
la foulée : la machine est partagée, seul le rapport des deux résiste à la charge.

Verdict :
---------
Mesuré le 2026-11-29 (sherpa-onnx 2.0.1, int8, CPU, M2 Max chargé). Écart de
WER apparié, mêmes fichiers, intervalle à 95 % par rééchantillonnage des
fichiers ; vitesse en rapport au temps de Nemotron CTC int8 sur le même audio.

**En direct, ``nemotron35-stream`` devient le défaut.** Contre
``nemotron-segment`` (la tête CTC segment par segment, le défaut d'avant), sur
24 fichiers : −0,031 [−0,051, −0,008], 14 fichiers meilleurs pour 8 moins bons ;
Common Voice français 0,153 / 0,211, télévision 0,491 / 0,550, AMI 0,201 /
0,200, voix mêlées 0,439 / 0,423. Délai médian par mot 1,1 s contre 3,8 s
(17 s sur les voix mêlées, mesuré pendant une charge où le RTF passait 2).

**Mais seulement en continu.** ``nemotron35-segment``, le même modèle poussé
segment par segment comme la pipeline le faisait pour la tête CTC, perd le
gain : −0,003 [−0,031, +0,028] sur les mêmes 24 fichiers, AMI 0,253 contre
0,200, délai médian 5,5 s. Le modèle est à cache, il
lui faut le contexte du flux. D'où ``NemotronStreamStage.run_live``, qui
entend tout le PCM ; ``nemotron35-listener`` mesure ce code-là, livré.

**Et sans jamais le remettre à zéro.** Avec des fins d'énoncé sherpa-onnx
(2,4 s / 1,2 s de silence, 20 s de parole), l'écoute livrée perdait à son tour
tout le gain : −0,001 [−0,033, +0,038], AMI 0,267. Chaque remise à zéro vide
l'état du décodeur et le cache de l'encodeur ; même sans la règle des 20 s,
les remises dans les silences coûtaient (AMI IS1008b 0,293 contre 0,216). Sans
fin d'énoncé : −0,029 [−0,051, −0,005], 14 fichiers meilleurs pour 8 ; le WER
du flux continu à l'identique sur 20 fichiers sur 24, les quatre autres
s'écartent des mots tombés entre deux segments du VAD (AMI 0,205 contre 0,201).
Cinquante-cinq minutes d'écoute d'une traite gardent une mémoire plate (1,3 Go).
Les RTF de cette série (médiane 2,5) sont ceux d'une machine à charge 44 ;
en alternance sur le même fichier, l'écoute va au moins aussi vite que le flux
d'un bloc (0,65 contre 0,94, puis 1,58 contre 2,22).

**Hors ligne, rien ne change.** ``nemotron35-stream`` : +0,002 [−0,033, +0,039]
sur 100 fichiers, mieux en Common Voice français (−0,067 [−0,116, −0,015]),
moins bien en anglais lu, 4,6 à 5,9 fois plus lent. ``parakeet`` : +0,037
[+0,021, +0,061] ; excellent en lecture (Common Voice français 0,119 contre
0,266, anglais 0,014 contre 0,067), il s'effondre sur les voix mêlées
(+0,342 [+0,265, +0,426]) : sur une fenêtre où deux voix et deux langues se
croisent il en garde une et efface le reste (13 mots sur 79 pour
``mix_0001``), et en direct à la télévision il rend 0,747. Le chiffre public
(5,40 en français) mesure de la lecture, la langue donnée ; ce n'est pas notre
cas.

Usage
-----
    PYTHONPATH=. .venv/bin/python studies/asr_sherpa_candidates.py \\
        --models "$VH_NEMOTRON_STUDY" \\
        --nemotron-graph "$VH_NEMOTRON_STUDY/onnx/nemotron-asr-ctc.int8.onnx"
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import click
import numpy as np

from vocal_helper.bench import wer_report

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from asr_live_whisper_vs_nemotron import CLOSE_S, segments  # noqa: E402
from asr_nemotron_online import _cropped_reference  # noqa: E402
from asr_nemotron_vs_whisper_offline import _load, corpus  # noqa: E402
from asr_rumble_flash import MAX_CHUNK_S, PAD_S, _windows, nemotron_rtf, summarize  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "asr_sherpa_candidates.json"
SR = 16000
PARAKEET = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
STREAMING = "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"
#: Le morceau du graphe exporté : chaque pas de décodage en consomme un.
CHUNK_S = 0.56
#: Ce qu'un jeton couvre d'audio après son horodatage (une trame de 80 ms).
TOKEN_S = 0.08


class Parakeet:
    """Parakeet TDT v3 int8 par sherpa-onnx : une liste de signaux, une liste de textes."""

    def __init__(self, folder: pathlib.Path, threads: int) -> None:
        """Ouvrir les trois graphes du transducteur."""
        import sherpa_onnx

        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            str(folder / "encoder.int8.onnx"),
            str(folder / "decoder.int8.onnx"),
            str(folder / "joiner.int8.onnx"),
            str(folder / "tokens.txt"),
            num_threads=threads,
            model_type="nemo_transducer",
        )

    def __call__(self, signals: list[np.ndarray]) -> list[str]:
        """Un texte par signal, décodés ensemble."""
        streams = []
        for signal in signals:
            stream = self.rec.create_stream()
            stream.accept_waveform(SR, np.asarray(signal, dtype=np.float32))
            streams.append(stream)
        self.rec.decode_streams(streams)
        return [s.result.text.strip() for s in streams]


class Streaming:
    """Nemotron 3.5 ASR en flux, int8, morceaux de 0,56 s, langue découverte."""

    def __init__(self, folder: pathlib.Path, threads: int) -> None:
        """Ouvrir le transducteur en ligne."""
        import sherpa_onnx

        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(folder / "encoder.int8.onnx"),
            decoder=str(folder / "decoder.int8.onnx"),
            joiner=str(folder / "joiner.int8.onnx"),
            tokens=str(folder / "tokens.txt"),
            num_threads=threads,
            provider="cpu",
        )

    def whole(self, audio: np.ndarray) -> str:
        """Le texte d'un segment fermé, poussé d'un coup dans un flux neuf."""
        stream = self.rec.create_stream()
        stream.set_option("language", "auto")
        stream.accept_waveform(SR, np.asarray(audio, dtype=np.float32))
        stream.accept_waveform(SR, np.zeros(int(0.6 * SR), dtype=np.float32))
        stream.input_finished()
        while self.rec.is_ready(stream):
            self.rec.decode_stream(stream)
        return self.rec.get_result_all(stream).text.strip()

    def __call__(self, audio: np.ndarray) -> tuple[str, float, float]:
        """Pousser ``audio`` en temps réel simulé ; texte, délai moyen par jeton, RTF."""
        stream = self.rec.create_stream()
        stream.set_option("language", "auto")
        step = int(CHUNK_S * SR)
        emitted: list[float] = []  # instant d'émission de chaque jeton, dans l'ordre
        clock, spent = 0.0, 0.0  # l'horloge murale simulée, le calcul cumulé
        pieces = [audio[i : i + step] for i in range(0, len(audio), step)]
        pieces.append(np.zeros(int(0.6 * SR), dtype=np.float32))  # vider le contexte droit
        fed = 0.0
        for k, piece in enumerate(pieces):
            fed += len(piece) / SR
            stream.accept_waveform(SR, piece)
            if k == len(pieces) - 1:
                stream.input_finished()
            t0 = time.perf_counter()
            while self.rec.is_ready(stream):
                self.rec.decode_stream(stream)
            elapsed = time.perf_counter() - t0
            spent += elapsed
            # Le calcul commence quand l'audio est là et que le précédent a fini.
            clock = max(clock, fed) + elapsed
            n = len(self.rec.get_result_all(stream).tokens)
            emitted += [clock] * (n - len(emitted))
        result = self.rec.get_result_all(stream)
        stamps = list(result.timestamps)[: len(emitted)]
        delays = [e - (s + TOKEN_S) for e, s in zip(emitted, stamps, strict=False)]
        delay = float(np.mean(delays)) if delays else 0.0
        return result.text.strip(), delay, spent / (len(audio) / SR)


def listened(folder: pathlib.Path, threads: int, audio: np.ndarray) -> tuple[str, float, float]:
    """Le code livré : :class:`vocal_helper.nemotron_stream.Listener` entend tout le flux.

    Trames de 100 ms, remises à zéro aux fins d'énoncé, mots repris par segment
    Silero dans l'ordre, comme ``NemotronStreamStage.run_live`` derrière la
    diarisation. Horloge simulée comme :meth:`Streaming.__call__` : un segment
    est prêt quand il est fermé (fin + 300 ms) et que le décodeur a dépassé sa
    fin ; délai d'un mot = cet instant moins le milieu de son segment, moyenne
    pondérée par mot comme :func:`per_segment`.
    """
    from vocal_helper.nemotron_stream import LOOKAHEAD_S, Listener, NemotronStreamAsr

    listener = Listener(NemotronStreamAsr(folder, threads=threads))
    step = int(0.1 * SR)
    reached: list[tuple[float, float]] = []  # (audio entendue, instant simulé)
    clock = spent = 0.0
    for i in range(0, len(audio), step):
        t0 = time.perf_counter()
        listener.feed({"t0": i / SR, "sample_rate": SR, "pcm": audio[i : i + step]})
        elapsed = time.perf_counter() - t0
        spent += elapsed
        fed = min(len(audio), i + step) / SR
        clock = max(clock, fed) + elapsed
        reached.append((fed - LOOKAHEAD_S, clock))
    listener.finish()
    texts, delays, weights = [], [], []
    for seg in segments(audio):
        words = listener.take(seg["t0"], seg["t1"])
        if not words:
            continue
        done = next((c for h, c in reached if h >= seg["t1"]), clock)
        ready = max(seg["t1"] + CLOSE_S, done)
        texts.append(" ".join(w.text for w in words))
        delays.append(ready - (seg["t0"] + seg["t1"]) / 2)
        weights.append(len(words))
    delay = float(np.average(delays, weights=weights)) if delays else 0.0
    return " ".join(texts), delay, spent / (len(audio) / SR)


def packed(audio: np.ndarray) -> list[np.ndarray]:
    """Segments Silero regroupés en fenêtres d'au plus 30 s, comme ``asr_rumble_flash.offline``."""
    from vocal_helper.asr import _pack_segments

    segs = segments(audio)
    for seg in segs:
        seg["sample_rate"] = SR
    pad = np.zeros(int(PAD_S * SR), dtype=np.float32)
    signals: list[np.ndarray] = []
    for chunk in _pack_segments(segs, MAX_CHUNK_S):
        signals += _windows(np.concatenate([p for s in chunk for p in (pad, s["pcm"])][1:]))
    return signals


def per_segment(engine: Parakeet | Streaming, audio: np.ndarray) -> tuple[str, float, float]:
    """Chaque segment Silero seul : texte, délai moyen par mot, RTF.

    Avec :class:`Streaming`, chaque segment est un flux neuf poussé d'un coup :
    c'est ainsi qu'il entre dans la pipeline, derrière la diarisation.
    """
    texts, delays, weights, spent = [], [], [], 0.0
    segs = segments(audio)
    for seg in segs:
        t0 = time.perf_counter()
        if isinstance(engine, Streaming):
            text = engine.whole(seg["pcm"])
        else:
            text = " ".join(t for t in engine(_windows(seg["pcm"])) if t)
        elapsed = time.perf_counter() - t0
        spent += elapsed
        if text:
            texts.append(text)
            delays.append((seg["t1"] - seg["t0"]) / 2 + CLOSE_S + elapsed)
            weights.append(len(text.split()))
    seconds = sum(s["t1"] - s["t0"] for s in segs) or 1.0
    delay = float(np.average(delays, weights=weights)) if delays else 0.0
    return " ".join(texts), delay, spent / seconds


@click.command()
@click.option("--models", type=click.Path(path_type=pathlib.Path, exists=True), required=True)
@click.option("--threads", default=6, show_default=True)
@click.option("--engines", "engine_names", default="parakeet,nemotron35-stream", show_default=True)
@click.option("--corpora", default="cv-fr,cv-en,bagarre-rich,ami,tv-fr", show_default=True)
@click.option("--modes", default="offline,live", show_default=True)
@click.option("--limit", default=40, show_default=True, help="Fichiers par corpus hors ligne.")
@click.option("--live-limit", default=12, show_default=True, help="Fichiers par corpus en direct.")
@click.option("--crop-s", default=300.0, show_default=True, help="Coupe en direct.")
@click.option(
    "--nemotron-graph",
    type=click.Path(path_type=pathlib.Path, exists=True),
    default=None,
    help="Graphe Nemotron CTC int8 : son RTF est pris sur chaque fichier hors ligne.",
)
def main(
    models: pathlib.Path,
    threads: int,
    engine_names: str,
    corpora: str,
    modes: str,
    limit: int,
    live_limit: int,
    crop_s: float,
    nemotron_graph: pathlib.Path | None,
) -> None:
    """Chaque moteur sur chaque fichier, dans chaque régime ; JSON reprenable."""
    wanted = engine_names.split(",")
    parakeet = Parakeet(models / PARAKEET, threads) if "parakeet" in wanted else None
    streaming = (
        Streaming(models / STREAMING, threads)
        if {"nemotron35-stream", "nemotron35-segment"} & set(wanted)
        else None
    )
    nemotron = None
    if nemotron_graph is not None:
        from vocal_helper.nemotron_asr import NemotronOnnxAsr

        nemotron = NemotronOnnxAsr(nemotron_graph, providers=["CPUExecutionProvider"])
        nemotron.transcribe(np.zeros(SR, dtype=np.float32), SR)
    results = json.loads(OUT.read_text()) if OUT.exists() else {"rows": []}
    done = {(r["mode"], r["corpus"], r["id"], r["engine"]) for r in results["rows"]}
    for mode in modes.split(","):
        for name in corpora.split(","):
            if mode == "live" and name == "cv-en":
                continue  # l'étude en direct ne l'a pas : rien à quoi comparer
            n = limit if mode == "offline" else live_limit
            for ident, path, reference, *crop in corpus(name, n):
                todo = [e for e in wanted if (mode, name, ident, e) not in done]
                if not todo:
                    continue
                try:
                    audio = _load(path)
                except (OSError, RuntimeError):
                    print(name, ident, "illisible, sauté", flush=True)
                    continue
                if mode == "offline":
                    if crop:
                        audio = audio[: int(crop[0] * SR)]
                else:
                    audio = audio[: int(min(crop[0] if crop else crop_s, crop_s) * SR)]
                    if name in ("ami", "tv-fr"):
                        reference = _cropped_reference(name, path, len(audio) / SR)
                paired = None
                if mode == "offline" and nemotron is not None:
                    paired = round(nemotron_rtf(nemotron, audio), 4)
                for engine in todo:
                    row: dict = {"mode": mode, "corpus": name, "id": ident, "engine": engine}
                    if engine == "nemotron35-listener":
                        if mode == "offline":
                            continue
                        text, delay, rtf = listened(models / STREAMING, threads, audio)
                        row["delay_mean_s"] = round(delay, 3)
                    elif engine == "nemotron35-segment":
                        if mode == "offline":
                            continue  # hors ligne, le flux entier est déjà mesuré
                        text, delay, rtf = per_segment(streaming, audio)
                        row["delay_mean_s"] = round(delay, 3)
                    elif engine == "nemotron35-stream":
                        text, delay, rtf = streaming(audio)
                        if mode == "live":
                            row["delay_mean_s"] = round(delay, 3)
                    elif mode == "offline":
                        t0 = time.perf_counter()
                        text = " ".join(t for t in parakeet(packed(audio)) if t)
                        rtf = (time.perf_counter() - t0) / (len(audio) / SR)
                    else:
                        text, delay, rtf = per_segment(parakeet, audio)
                        row["delay_mean_s"] = round(delay, 3)
                    report = wer_report(reference, text)
                    row |= {
                        "seconds": round(len(audio) / SR, 2),
                        "rtf": round(rtf, 4),
                        "wer": report.get("wer"),
                        "ref_words": report.get("ref_words") or len(reference.split()),
                        "hypothesis": text[:2000],
                    }
                    if paired is not None:
                        row["nemotron_rtf"] = paired
                    results["rows"].append(row)
                    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
                    print(mode, name, ident, engine, row["wer"], row["rtf"], flush=True)
    results["summary"] = summarize(results["rows"])
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(json.dumps(results["summary"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
