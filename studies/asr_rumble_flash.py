"""Rumble-2-Flash (Reson8, 0,5 Md) contre Nemotron 3.5 et whisper, hors ligne et en direct.

Pourquoi cette mesure
---------------------
Rumble-2-Flash est sorti le 2026-11-18 sous Apache 2.0 : un ajustement distillé
de Qwen3-ASR-0.6B (encodeur audio + décodeur LLM), 45 langues, langue
découverte par le modèle lui-même, chiffres en chiffres, hésitations retirées.
Le classement public (Open ASR Leaderboard) le met sur la frontière de Pareto
taille/justesse et vitesse/justesse de la piste multilingue, à côté de
Nemotron 3.5 Transcribe et de Qwen3-ASR 1.7B ; 7,21 % de WER moyen en
français. Ces chiffres viennent de lectures de livres et de discours
préparés, sur un H200 par lots pleins. La question ici est autre : sur nos
corpus (réunions, voix mêlées, télévision) et sur un portable, fait-il mieux
que le défaut actuel, l'encodeur Nemotron en ONNX ?

Les deux régimes, comme les études qu'il prolonge
-------------------------------------------------
- ``rumble`` (hors ligne, comme ``asr_nemotron_vs_whisper_offline.py``) : le
  fichier entier, découpé par Silero en segments regroupés en fenêtres d'au
  plus 30 s (``_pack_segments``, comme ``NemotronAsrStage`` en lot), un appel
  par fenêtre, langue découverte par le modèle ;
- ``rumble-segment`` (direct, comme ``asr_live_whisper_vs_nemotron.py``) :
  les mêmes segments Silero, chacun transcrit seul dès qu'il est fermé ; un
  segment de plus de 30 s est coupé en fenêtres de 30 s.

Mêmes fichiers, mêmes coupes, même normalisation (``vocal_helper.bench``) :
le résumé place chaque ligne à côté des moteurs déjà mesurés dans
``asr_nemotron_vs_whisper_offline.json`` et ``asr_live_whisper_vs_nemotron.json``.

Le modèle passe par transformers et torch : il n'existe ni graphe ONNX ni
port whisper.cpp. Ce n'est donc pas encore un candidat à la place de
Nemotron dans le paquet, qui est sans torch ; c'est la mesure qui dira si un
export vaut la peine.

Verdict :
---------
**Pas adopté.** Mesuré le 2026-11-29 en bfloat16 sur MPS (M2 Max chargé), écart
de WER apparié contre Nemotron CTC int8 sur les mêmes fichiers, intervalle à
95 % par rééchantillonnage des fichiers :

- hors ligne, 100 fichiers : +0,022 [−0,036, +0,082], rien de significatif.
  Common Voice anglais 0,023 contre 0,067 (−0,044 [−0,077, −0,016]) mais
  whisper y fait 0,012 ; Common Voice français 0,258 contre 0,266 ; voix
  mêlées 0,408 contre 0,361 ;
- en direct, segment par segment, 24 fichiers : −0,035 [−0,074, −0,004] contre
  ``nemotron-segment`` — AMI 0,197 / 0,200, voix mêlées 0,405 / 0,423,
  Common Voice français 0,097 / 0,211, télévision 0,490 / 0,550 — mais avec un
  RTF de 1 à 2,1 : il ne suit pas le temps réel ici, d'où un délai médian de
  12 s au lieu de 3,8 s ;
- 2,3 à 4,6 fois le temps de Nemotron CTC sur le même fichier, et torch.

Le port int8 de sherpa-onnx (TypeWhisper) ne sauve pas la mise : moins juste
que l'original sur les mêmes extraits (« Dresde » pour « Dreux ») et tronqué à 512 jetons au
total, une fenêtre de 30 s rend quatre mots. Le gain en direct est réel, mais
``nemotron35-stream`` (``asr_sherpa_candidates.py``) l'obtient aussi
(−0,031), sans torch, en temps réel, avec un délai d'une seconde. Rumble
redevient un candidat le jour où un export ONNX complet existe et où l'on
transcrit sur GPU.

Usage
-----
    PYTHONPATH=. python studies/asr_rumble_flash.py --device mps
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

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "asr_rumble_flash.json"
OFFLINE = HERE / "asr_nemotron_vs_whisper_offline.json"
LIVE = HERE / "asr_live_whisper_vs_nemotron.json"
SR = 16000
MODEL_ID = "Reson8/Rumble-2-Flash"
#: La plus longue fenêtre confiée au modèle, celle de ``NemotronAsrStage``.
MAX_CHUNK_S = 30.0
#: Le silence glissé entre deux segments d'une même fenêtre (``asr._BATCH_PAD_S``).
PAD_S = 0.3


class Rumble:
    """Rumble-2-Flash par transformers : une liste de signaux, une liste de textes.

    Parameters
    ----------
    device : str
        ``"mps"``, ``"cuda"`` ou ``"cpu"``.
    dtype : str
        ``"bfloat16"``, ``"float16"`` ou ``"float32"``.
    batch : int
        Fenêtres par appel à ``generate`` hors ligne.
    """

    def __init__(self, device: str, dtype: str, batch: int) -> None:
        """Charger le processeur et les poids sur ``device``."""
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.device = device
        self.batch = batch
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.model = (
            AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=getattr(torch, dtype))
            .to(device)
            .eval()
        )

    def __call__(self, signals: list[np.ndarray]) -> list[tuple[str | None, str]]:
        """``(langue découverte, texte)`` pour chaque signal, par lots de ``batch``."""
        import torch

        out: list[tuple[str | None, str]] = []
        for i in range(0, len(signals), self.batch):
            group = [np.asarray(s, dtype=np.float32) for s in signals[i : i + self.batch]]
            inputs = self.processor.apply_transcription_request(audio=group).to(
                self.device, dtype=self.model.dtype
            )
            with torch.inference_mode():
                ids = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
            parsed = self.processor.decode(
                ids[:, inputs["input_ids"].shape[-1] :], return_format="parsed"
            )
            out += [(p.get("language"), (p.get("transcription") or "").strip()) for p in parsed]
        return out


def _windows(pcm: np.ndarray) -> list[np.ndarray]:
    """Un signal coupé en fenêtres d'au plus :data:`MAX_CHUNK_S`."""
    step = int(MAX_CHUNK_S * SR)
    return [pcm[i : i + step] for i in range(0, len(pcm), step)] or [pcm]


def nemotron_rtf(nemotron, audio: np.ndarray) -> float:
    """Le RTF de Nemotron int8 sur le même fichier, mesuré dans la foulée.

    La machine des mesures est partagée : un RTF seul ne dit rien d'un jour à
    l'autre. Le rapport entre deux moteurs chronométrés coup sur coup, lui,
    résiste à la charge.
    """
    t0 = time.perf_counter()
    nemotron.transcribe(audio, SR)
    return (time.perf_counter() - t0) / (len(audio) / SR)


def offline(rumble: Rumble, audio: np.ndarray) -> tuple[str, float, list]:
    """Le fichier entier : segments Silero regroupés en fenêtres de 30 s ; texte, RTF, langues."""
    from vocal_helper.asr import _pack_segments

    t0 = time.perf_counter()
    segs = segments(audio)
    for seg in segs:
        seg["sample_rate"] = SR
    pad = np.zeros(int(PAD_S * SR), dtype=np.float32)
    signals: list[np.ndarray] = []
    for chunk in _pack_segments(segs, MAX_CHUNK_S):
        joined = np.concatenate([p for s in chunk for p in (pad, s["pcm"])][1:])
        signals += _windows(joined)
    results = rumble(signals) if signals else []
    rtf = (time.perf_counter() - t0) / (len(audio) / SR)
    return " ".join(t for _, t in results if t), rtf, sorted({lang for lang, _ in results if lang})


def live(rumble: Rumble, audio: np.ndarray) -> tuple[str, float, float]:
    """Chaque segment Silero seul, dès sa fermeture ; texte, délai moyen par mot, RTF."""
    texts, delays, weights, spent = [], [], [], 0.0
    segs = segments(audio)
    for seg in segs:
        t0 = time.perf_counter()
        text = " ".join(t for _, t in rumble(_windows(seg["pcm"])) if t)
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
@click.option("--device", default="mps", show_default=True)
@click.option("--dtype", default="bfloat16", show_default=True)
@click.option("--batch", default=8, show_default=True, help="Fenêtres par appel hors ligne.")
@click.option("--corpora", default="cv-fr,cv-en,bagarre-rich,ami,tv-fr", show_default=True)
@click.option("--modes", default="offline,live", show_default=True)
@click.option("--limit", default=40, show_default=True, help="Fichiers par corpus hors ligne.")
@click.option("--live-limit", default=12, show_default=True, help="Fichiers par corpus en direct.")
@click.option("--crop-s", default=300.0, show_default=True, help="Coupe en direct.")
@click.option(
    "--nemotron-graph",
    type=click.Path(path_type=pathlib.Path, exists=True),
    default=None,
    help="Graphe Nemotron int8 : son RTF est pris sur chaque fichier hors ligne, coup sur coup.",
)
def main(
    device: str,
    dtype: str,
    batch: int,
    corpora: str,
    modes: str,
    limit: int,
    live_limit: int,
    crop_s: float,
    nemotron_graph: pathlib.Path | None,
) -> None:
    """Chaque fichier dans chaque régime ; JSON reprenable, puis le résumé croisé."""
    rumble = Rumble(device, dtype, batch)
    nemotron = None
    if nemotron_graph is not None:
        from vocal_helper.nemotron_asr import NemotronOnnxAsr

        nemotron = NemotronOnnxAsr(nemotron_graph, providers=["CPUExecutionProvider"])
        nemotron.transcribe(np.zeros(SR, dtype=np.float32), SR)
    # Préchauffer : le premier appel compile les noyaux, ce n'est pas du calcul utile.
    rumble([np.random.default_rng(0).normal(0, 0.01, SR).astype(np.float32)])
    engine = f"rumble-{dtype}-{device}"
    results = json.loads(OUT.read_text()) if OUT.exists() else {"rows": []}
    done = {(r["mode"], r["corpus"], r["id"], r["engine"]) for r in results["rows"]}
    for mode in modes.split(","):
        for name in corpora.split(","):
            if mode == "live" and name == "cv-en":
                continue  # l'étude en direct ne l'a pas : rien à quoi comparer
            for ident, path, reference, *crop in corpus(
                name, limit if mode == "offline" else live_limit
            ):
                if (mode, name, ident, engine) in done:
                    continue
                try:
                    audio = _load(path)
                except (OSError, RuntimeError):
                    print(name, ident, "illisible, sauté", flush=True)
                    continue
                row: dict = {"mode": mode, "corpus": name, "id": ident, "engine": engine}
                if mode == "offline":
                    if crop:
                        audio = audio[: int(crop[0] * SR)]
                    text, rtf, langs = offline(rumble, audio)
                    row |= {"languages": langs}
                    if nemotron is not None:
                        row |= {"nemotron_rtf": round(nemotron_rtf(nemotron, audio), 4)}
                else:
                    audio = audio[: int(min(crop[0] if crop else crop_s, crop_s) * SR)]
                    if name in ("ami", "tv-fr"):
                        reference = _cropped_reference(name, path, len(audio) / SR)
                    text, delay, rtf = live(rumble, audio)
                    row |= {"delay_mean_s": round(delay, 3)}
                report = wer_report(reference, text)
                row |= {
                    "seconds": round(len(audio) / SR, 2),
                    "rtf": round(rtf, 4),
                    "wer": report.get("wer"),
                    "ref_words": report.get("ref_words") or len(reference.split()),
                    "hypothesis": text[:2000],
                }
                results["rows"].append(row)
                OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
                print(mode, name, ident, row["wer"], row["rtf"], flush=True)
    results["summary"] = summarize(results["rows"])
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(json.dumps(results["summary"], indent=1, ensure_ascii=False))


def _pooled(rows: list[dict], ids: set[str]) -> tuple[float | None, int]:
    """WER pondéré par les mots de référence, restreint aux fichiers ``ids``."""
    kept = [r for r in rows if r["id"] in ids and r["wer"] is not None]
    words = sum(r["ref_words"] for r in kept)
    if not words:
        return None, 0
    return round(sum(r["wer"] * r["ref_words"] for r in kept) / words, 4), len(kept)


def summarize(rows: list[dict]) -> dict:
    """Par régime et corpus : Rumble et les moteurs déjà mesurés, sur les mêmes fichiers seulement."""
    prior = {"offline": [], "live": []}
    if OFFLINE.exists():
        for r in json.loads(OFFLINE.read_text())["rows"]:
            strict = r["strict"]
            prior["offline"].append(
                {**r, "wer": strict.get("wer"), "ref_words": strict.get("ref_words", 0)}
            )
    if LIVE.exists():
        prior["live"] = json.loads(LIVE.read_text())["rows"]
    out: dict = {}
    for mode in ("offline", "live"):
        mine = [r for r in rows if r["mode"] == mode]
        for name in sorted({r["corpus"] for r in mine}):
            here = [r for r in mine if r["corpus"] == name]
            table: dict = {}
            for engine in sorted({r["engine"] for r in here}):
                ers = [r for r in here if r["engine"] == engine]
                ids = {r["id"] for r in ers}
                wer, n = _pooled(ers, ids)
                cell = {
                    "files": n,
                    "wer": wer,
                    "rtf_median": float(np.median([r["rtf"] for r in ers])),
                }
                if mode == "live":
                    cell["delay_median_s"] = float(np.median([r["delay_mean_s"] for r in ers]))
                table[engine] = cell
                others = [r for r in prior[mode] if r["corpus"] == name]
                for other in sorted({r["engine"] for r in others}):
                    wer_o, n_o = _pooled([r for r in others if r["engine"] == other], ids)
                    if n_o:
                        table.setdefault(other, {"files": n_o, "wer": wer_o})
            out[f"{mode}/{name}"] = table
    return out


if __name__ == "__main__":
    main()
