"""Transcription par Nemotron 3.5 ASR en flux, sans torch : sherpa-onnx.

Pourquoi ce module
------------------
``nvidia/nemotron-3.5-asr-streaming-0.6b`` est un transducteur FastConformer à
cache, entraîné pour le flux : il lit l'audio par morceaux de 560 ms (l'export
choisi ici) et découvre la langue seul (``language="auto"``), 40 locales. Sur
nos corpus, en direct, il fait mieux que l'encodeur CTC de Nemotron 3.5
Transcribe : −0,031 de WER apparié sur 24 fichiers, intervalle à 95 %
[−0,051, −0,008], et −0,029 [−0,051, −0,005] pour :class:`Listener` tel que
livré (``studies/asr_sherpa_candidates.py``). Hors ligne il ne fait
pas mieux que la tête CTC, qui va quatre à six fois plus vite : il n'est donc
le défaut qu'en direct (:func:`vocal_helper.pipeline.choose_asr_engine`).

Le modèle est l'export int8 de sherpa-onnx (encodeur, décodeur, joint), publié
par le projet sherpa-onnx dans sa version ``asr-models`` ; sherpa-onnx est déjà
une dépendance du paquet. Licence du modèle : OpenMDW-1.1 (NVIDIA), usage
commercial permis, la licence et les mentions d'origine accompagnent toute
redistribution.

Le modèle ponctue et met les majuscules. sherpa-onnx ne rend pas la langue
détectée : ``language`` reste ``None``, la découverte de langue revient à
:mod:`vocal_helper.lid`, comme pour la tête CTC.

Deux façons de l'entendre
-------------------------
Le modèle est à cache : il veut le flux continu, pas des segments isolés.
Poussé segment par segment, il perd ce qu'il gagne : −0,003 [−0,031, +0,028]
au lieu de −0,031, AMI 0,253 au lieu de 0,201. En direct,
:meth:`NemotronStreamStage.run_live` lui fait donc écouter **tout** le PCM de
la source, par :class:`Listener`, sans jamais le remettre à zéro (les fins
d'énoncé de sherpa-onnx coûtaient autant que les segments), et chaque segment
diarisé reprend les mots dont le milieu tombe dans son intervalle. La pipeline
le branche ainsi dès qu'un étage ASR expose ``run_live``. Hors ligne, ou appelé
par :meth:`~NemotronStreamStage.run`, il retombe sur le chemin par segments.
"""

from __future__ import annotations

import asyncio
import logging
import os
import tarfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vocal_helper.nemotron_asr import NemotronAsrStage, Transcript, Word

logger = logging.getLogger(__name__)

__all__ = [
    "MODEL_NAME",
    "Listener",
    "NemotronStreamAsr",
    "NemotronStreamStage",
    "resolve_model",
]

#: Le dossier de l'export, tel que sherpa-onnx le publie.
MODEL_NAME = "sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-560ms-int8-2026-06-11"

#: L'archive officielle ; ``$VH_NEMOTRON_STREAM_URL`` la remplace (miroir).
DEFAULT_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/" + MODEL_NAME + ".tar.bz2"
)

#: La variable qui désigne un dossier déjà extrait.
MODEL_ENV = "VH_NEMOTRON_STREAM_MODEL"

#: La variable qui remplace l'adresse de l'archive.
URL_ENV = "VH_NEMOTRON_STREAM_URL"

#: Les fichiers de l'export et leur empreinte, vérifiées après extraction.
MODEL_FILES: dict[str, str] = {
    "encoder.int8.onnx": "012e9321373af99021415e0b0eb3ec827b4be3153be6f30d9b448fe65e896e68",
    "decoder.int8.onnx": "19f9c98fc6d0a2c33a65a43b36fdb2e914c26c0aa9764be3aebc502a1e982fb0",
    "joiner.int8.onnx": "4101c7c679a0bc30483794b27a059e34e79232aa2068d78d51231a22c8b0d7ce",
    "tokens.txt": "729cc103155bafa785f9cd45746cd41cabe97eab7182fc04d594129587958f8a",
}

#: La durée d'une trame de l'encodeur, donc d'un jeton au plus.
TOKEN_S = 0.08

#: Le silence poussé après un segment : il vide le contexte droit du morceau.
TAIL_S = 0.6

#: Le retard du décodeur sur l'audio reçu : un morceau de 560 ms et son contexte droit.
LOOKAHEAD_S = 0.6

#: La marge autour d'un segment dans laquelle un mot lui revient encore.
SLACK_S = 0.3


def resolve_model() -> Path:
    """Le dossier du modèle, téléchargé et extrait une fois puis lu du cache.

    Ordre : ``$VH_NEMOTRON_STREAM_MODEL`` s'il est défini, sinon le cache
    (``$VH_CACHE_DIR/<MODEL_NAME>``, par défaut ``~/.cache/vocal-helper``),
    rempli au besoin depuis ``$VH_NEMOTRON_STREAM_URL`` ou :data:`DEFAULT_URL`.
    Sur l'adresse par défaut, l'empreinte de chaque fichier extrait est vérifiée.

    Raises
    ------
    ValueError
        Si un fichier extrait de l'archive officielle n'a pas l'empreinte attendue.
    """
    if os.environ.get(MODEL_ENV):
        return Path(os.environ[MODEL_ENV]).expanduser()
    cache = Path(os.environ.get("VH_CACHE_DIR", Path.home() / ".cache" / "vocal-helper"))
    folder = cache / MODEL_NAME
    if all((folder / name).exists() for name in MODEL_FILES):
        return folder
    url = os.environ.get(URL_ENV, "").strip() or DEFAULT_URL
    archive = cache / (MODEL_NAME + ".tar.bz2")
    cache.mkdir(parents=True, exist_ok=True)
    import os_helper as osh

    logger.info("téléchargement de %s (475 Mo, une fois)", url)
    # Le contrôle préalable d'os-helper est un HEAD sans suivi de redirection : il
    # prend la redirection 302 des versions GitHub pour une adresse morte.
    osh.download_file(url, str(archive), check_url=False)
    with tarfile.open(archive, "r:bz2") as tar:
        members = [m for m in tar.getmembers() if Path(m.name).name in MODEL_FILES]
        if hasattr(tarfile, "data_filter"):
            tar.extractall(cache, members=members, filter="data")
        else:  # Python sans le filtre : les noms sont déjà restreints aux fichiers attendus
            tar.extractall(cache, members=members)  # noqa: S202
    if url == DEFAULT_URL:
        for name, digest in MODEL_FILES.items():
            if _sha256(folder / name) != digest:
                raise ValueError(f"empreinte inattendue pour {folder / name}")
    archive.unlink(missing_ok=True)
    return folder


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokens_to_words(tokens: list[str], starts: list[float], end_s: float) -> list[Word]:
    """Regrouper des pièces en mots horodatés : une espace en tête ouvre un mot.

    Un mot finit où commence le jeton suivant, au plus une trame après son
    dernier jeton ; le dernier finit au plus à ``end_s``.

    >>> [(w.text, w.start_s) for w in tokens_to_words([" Bon", "jour", " à", " vous"],
    ...                                               [0.0, 0.16, 0.4, 0.56], 1.0)]
    [('Bonjour', 0.0), ('à', 0.4), ('vous', 0.56)]
    """
    words: list[Word] = []
    text, start, last = "", 0.0, 0.0
    for raw, at in zip(tokens, starts, strict=False):
        piece = raw.replace("▁", " ")
        if piece.startswith(" ") and text.strip():
            words.append(Word(text.strip(), start, min(at, last + TOKEN_S), 1.0))
            text = ""
        if not text.strip():
            start = at
        text += piece
        last = at
    if text.strip():
        words.append(Word(text.strip(), start, min(end_s, last + TOKEN_S), 1.0))
    return words


class NemotronStreamAsr:
    """Transcrire un signal fermé avec le transducteur en flux de Nemotron 3.5.

    Même interface que :class:`vocal_helper.nemotron_asr.NemotronOnnxAsr` :
    :meth:`transcribe` rend un :class:`~vocal_helper.nemotron_asr.Transcript`.

    Parameters
    ----------
    model : str or Path, optional
        Le dossier de l'export ; par défaut :func:`resolve_model`.
    threads : int, optional
        Fils du moteur ; ``None`` en prend 4.
    provider : str
        ``"cpu"`` (défaut), ``"cuda"`` ou ``"coreml"``, comme sherpa-onnx.
    """

    def __init__(
        self, model: str | Path | None = None, *, threads: int | None = None, provider: str = "cpu"
    ) -> None:
        """Repérer le modèle ; il se charge au premier appel."""
        self._model = Path(model) if model is not None else None
        self._threads = threads
        self._provider = provider
        self._recognizer: Any = None

    def _load(self) -> Any:
        if self._recognizer is None:
            import sherpa_onnx

            folder = self._model or resolve_model()
            # Pas de fin d'énoncé : chaque remise à zéro perd l'état du décodeur et
            # le cache de l'encodeur, et l'écoute avec les règles 2,4 s / 1,2 s / 20 s
            # perdait tout le gain du flux continu (AMI 0,267 au lieu de 0,201 ;
            # −0,001 [−0,033, +0,038] au lieu de −0,031, studies/asr_sherpa_candidates.py).
            # Sans elles, mêmes WER que le flux continu, fichier par fichier.
            self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                encoder=str(folder / "encoder.int8.onnx"),
                decoder=str(folder / "decoder.int8.onnx"),
                joiner=str(folder / "joiner.int8.onnx"),
                tokens=str(folder / "tokens.txt"),
                num_threads=int(self._threads or 4),
                provider=self._provider,
                enable_endpoint_detection=False,
            )
        return self._recognizer

    def transcribe(self, audio: NDArray[np.float32], sample_rate: int) -> Transcript:
        """Les mots horodatés d'un signal, poussé d'un coup dans un flux neuf."""
        recognizer = self._load()
        stream = recognizer.create_stream()
        stream.set_option("language", "auto")
        stream.accept_waveform(sample_rate, np.asarray(audio, dtype=np.float32))
        stream.accept_waveform(sample_rate, np.zeros(int(TAIL_S * sample_rate), np.float32))
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        result = recognizer.get_result_all(stream)
        end_s = len(audio) / sample_rate
        return Transcript(
            words=tokens_to_words(list(result.tokens), list(result.timestamps), end_s)
        )


class Listener:
    """Le flux entier, entendu au fil de l'eau : des trames dedans, des mots datés dehors.

    Sans asyncio, donc testable seul. :meth:`feed` et :meth:`take` peuvent venir
    de deux fils : un verrou les sérialise.

    Parameters
    ----------
    asr : NemotronStreamAsr
        Le modèle ; son reconnaisseur est chargé à la première trame.
    """

    def __init__(self, asr: NemotronStreamAsr) -> None:
        """Rien n'est entendu encore."""
        self._asr = asr
        self._lock = threading.Lock()
        self._stream: Any = None
        self._origin: float | None = None
        self._fed = 0  # échantillons poussés, silences de rattrapage compris
        self._rate = 16000
        self._final: list[Word] = []  # mots des énoncés clos, en temps absolu
        self._claimed = float("-inf")  # milieu du dernier mot déjà rendu
        self.finished = False

    @property
    def heard_s(self) -> float:
        """Jusqu'où les mots sont sûrs, en secondes depuis le début de la pipeline."""
        if self._origin is None:
            return float("-inf")
        if self.finished:
            return float("inf")
        return self._origin + self._fed / self._rate - LOOKAHEAD_S

    def feed(self, frame: dict) -> None:
        """Pousser une trame ; un trou dans les ``t0`` est comblé par du silence."""
        with self._lock:
            recognizer = self._asr._load()
            if self._stream is None:
                self._stream = recognizer.create_stream()
                self._stream.set_option("language", "auto")
                self._origin = float(frame["t0"])
                self._rate = int(frame["sample_rate"])
            gap = float(frame["t0"]) - (self._origin + self._fed / self._rate)
            if gap > 0.05:  # trames perdues : garder l'horloge du modèle sur celle de la source
                self._push(np.zeros(int(gap * self._rate), np.float32))
            self._push(np.asarray(frame["pcm"], dtype=np.float32))

    def finish(self) -> None:
        """Fin de la source : vider le contexte droit et clore le dernier énoncé."""
        with self._lock:
            if self._stream is not None:
                self._push(np.zeros(int(TAIL_S * self._rate), np.float32))
                self._stream.input_finished()
                self._decode()
                self._close()
                self._stream = None  # ses mots sont dans ``_final`` : ne pas les rendre deux fois
            self.finished = True

    def take(self, t0: float, t1: float) -> list[Word]:
        """Les mots pas encore rendus dont le milieu tombe dans ``[t0, t1]``, à la marge près.

        Les segments arrivent dans l'ordre : un mot rendu ne revient jamais, et
        un mot tombé entre deux segments, là où le VAD n'entend pas de parole,
        n'est rendu à personne.
        """
        with self._lock:
            words = self._final + self._current()
            out = []
            for word in words:
                mid = (word.start_s + word.end_s) / 2.0
                if self._claimed < mid <= t1 + SLACK_S and mid >= t0 - SLACK_S:
                    out.append(word)
            if out:
                last = out[-1]
                self._claimed = (last.start_s + last.end_s) / 2.0
            self._final = [w for w in self._final if (w.start_s + w.end_s) / 2.0 > self._claimed]
            return out

    def _push(self, pcm: NDArray[np.float32]) -> None:
        self._stream.accept_waveform(self._rate, pcm)
        self._fed += pcm.shape[0]
        self._decode()

    def _decode(self) -> None:
        recognizer = self._asr._load()
        while recognizer.is_ready(self._stream):
            recognizer.decode_stream(self._stream)
        # Jamais vrai avec :meth:`NemotronStreamAsr._load` ; gardé pour un
        # reconnaisseur réglé autrement, dont les mots restent alors en temps absolu.
        if recognizer.is_endpoint(self._stream):
            self._close()
            recognizer.reset(self._stream)

    def _close(self) -> None:
        self._final += self._current()

    def _current(self) -> list[Word]:
        """Les mots de l'énoncé en cours, en temps absolu."""
        if self._stream is None:
            return []
        result = self._asr._load().get_result_all(self._stream)
        if not result.tokens:
            return []
        base = self._origin + float(result.start_time)
        stamps = [base + float(t) for t in result.timestamps]
        return tokens_to_words(list(result.tokens), stamps, self._origin + self._fed / self._rate)


def _feed_all(listener: Listener, frames: list[dict]) -> None:
    for frame in frames:
        listener.feed(frame)


class NemotronStreamStage(NemotronAsrStage):
    """L'étage de transcription par Nemotron 3.5 en flux ; le défaut en direct.

    Même contrat et mêmes options que
    :class:`vocal_helper.nemotron_asr.NemotronAsrStage`, dont il reprend la mise
    bout à bout des segments et l'attribution des mots ; seul le modèle change.
    On le choisit par ``asr={"engine": "nemotron-stream"}``.

    Parameters
    ----------
    model : str or Path, optional
        Le dossier de l'export ; par défaut :func:`resolve_model`.
    batch, max_chunk_s, warmup
        Comme :class:`~vocal_helper.nemotron_asr.NemotronAsrStage`.
    threads : int, optional
        Fils du moteur.
    settle_s : float
        En direct, l'attente maximale d'un segment pour que le décodeur ait
        entendu sa fin (:meth:`run_live`).
    """

    def __init__(
        self,
        model: str | Path | None = None,
        *,
        batch: bool = False,
        max_chunk_s: float = 30.0,
        threads: int | None = None,
        warmup: bool = False,
        settle_s: float = 2.0,
        **_ignored: Any,
    ) -> None:
        """Préparer l'étage ; les options propres aux autres moteurs sont ignorées."""
        self.batch = batch
        self.warmup = warmup
        self.max_chunk_s = float(max_chunk_s)
        self.settle_s = float(settle_s)
        self._asr = NemotronStreamAsr(model, threads=threads)

    async def run_live(self, pcm: Any, inbox: Any, outbox: Any) -> None:
        """Entendre tout ``pcm`` ; pour chaque segment de ``inbox``, une énonciation.

        Un segment attend que le décodeur ait dépassé sa fin, au plus
        ``settle_s`` secondes : si le flux PCM prend du retard, on rend ce qui
        est déjà entendu plutôt que de bloquer la pipeline.
        """
        if self.warmup:
            await asyncio.to_thread(self._asr._load)
        listener = Listener(self._asr)
        progress = asyncio.Condition()

        async def hear() -> None:
            ended = False
            while not ended:
                if (frame := await pcm.get()) is None:
                    break
                # Ce qui attend déjà part en un seul aller-retour vers le fil de calcul.
                frames = [frame]
                while not pcm.empty():
                    if (more := pcm.get_nowait()) is None:
                        ended = True
                        break
                    frames.append(more)
                await asyncio.to_thread(_feed_all, listener, frames)
                async with progress:
                    progress.notify_all()
            await asyncio.to_thread(listener.finish)
            async with progress:
                progress.notify_all()

        hearing = asyncio.create_task(hear(), name="voh.asr.hear")
        try:
            while (seg := await inbox.get()) is not None:
                if hearing.done() and hearing.exception() is not None:
                    raise hearing.exception()  # type: ignore[misc]
                async with progress:
                    try:
                        await asyncio.wait_for(
                            progress.wait_for(lambda s=seg: listener.heard_s >= s["t1"]),
                            timeout=self.settle_s,
                        )
                    except asyncio.TimeoutError:  # pas encore ``TimeoutError`` en 3.10
                        logger.debug(
                            "segment %.2f–%.2f rendu avant d'être tout entendu",
                            seg["t0"],
                            seg["t1"],
                        )
                words = await asyncio.to_thread(listener.take, seg["t0"], seg["t1"])
                ws = [(w.start_s, w.end_s, w.text) for w in words]
                await outbox.put(
                    {
                        "t0": seg["t0"],
                        "t1": seg["t1"],
                        "speaker": seg["speaker"],
                        "text": " ".join(w[2] for w in ws),
                        "words": ws,
                        "language": None,
                    }
                )
            await hearing
        finally:
            if not hearing.done():
                hearing.cancel()
        await outbox.put(None)
