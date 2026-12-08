"""Transcription payante hors ligne : Scribe v3 contre Gladia solaria-3 et solaria-1.

Pourquoi cette mesure
---------------------
Le défaut payant hors ligne est Gladia ``solaria-3`` (``vocal_helper/cloud.py``).
Le classement public d'Artificial Analysis (AA-WER, lu le 2026-11-29) met
ElevenLabs Scribe v3 devant : 1,95 contre 3,23 pour ``solaria-3`` et 4,07 pour
``solaria-1``. Ces chiffres sont pris la langue donnée ; ici elle ne l'est
jamais, et ``solaria-3`` ne couvre que cinq langues. Reste à savoir si l'écart
tient sur nos corpus, langue à découvrir, et s'il vaut un changement de défaut.

Moteurs
-------
- ``scribe-v3`` : ``asr_cloud.elevenlabs_transcribe(model="scribe_v3")``, sans
  diarisation (seule la transcription est mesurée) ;
- ``gladia-solaria-3`` et ``gladia-solaria-1`` : ``asr_cloud.gladia_transcribe``,
  langue détectée par Gladia ;
- ``nemotron`` : la tête CTC int8 de Nemotron 3.5, le défaut gratuit hors ligne,
  sur le même audio, pour situer le prix de chaque point de WER.

Corpus
------
Ceux de ``asr_nemotron_vs_whisper_offline.py`` : ``ami``, ``bagarre-rich``,
``cv-fr`` et ``cv-en``. ``tv-fr`` est rapporté à part et n'entre pas dans le
verdict : sa référence vient de Gladia et le favoriserait. Il se limite à cinq
émissions de dix minutes (``TV_LIMIT``), comme l'étude hors ligne.

Méthode
-------
WER strict de ``vocal_helper.bench`` par fichier. Pour chaque paire de moteurs,
écart de WER apparié, pondéré par les mots de référence, sur les fichiers que
les deux ont transcrits ; intervalle à 95 % par rééchantillonnage des fichiers
(5000 tirages, graine 0), comme ``asr_sherpa_candidates.py``.

Appels payants : un fournisseur à la fois, une requête à la fois, une pause
tirée au hasard entre deux fichiers, arrêt au premier refus. Le registre de
``vocal_helper.wallet`` sert un fichier déjà payé sans le refacturer, modèle
compris dans la clé : une reprise ne coûte rien.

Verdict :
---------
À venir : les clés ``ELEVENLABS_API_KEY`` et ``GLADIA_API_KEY`` manquent.

Usage
-----
``VH_STUDY_DATA_ROOT`` et ``VH_TV_CORPUS`` désignent les corpus (``_paths.py``).

    .venv/bin/python studies/asr_paid_scribe_vs_gladia.py --engines nemotron
    .venv/bin/python studies/asr_paid_scribe_vs_gladia.py --summary
"""

from __future__ import annotations

import json
import pathlib
import random
import sys
import tempfile
import time

import click
import numpy as np
import soundfile as sf

from vocal_helper.bench import wer_report

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from asr_nemotron_vs_whisper_offline import _load, corpus  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "asr_paid_scribe_vs_gladia.json"
SR = 16000
ENGINES = ("nemotron", "scribe-v3", "gladia-solaria-3", "gladia-solaria-1")
#: Les corpus à vérité exacte, les seuls qui comptent dans le verdict.
SCORED = ("ami", "bagarre-rich", "cv-fr", "cv-en")
#: Émissions de tv-fr, dix minutes chacune : cinq, comme l'étude hors ligne.
TV_LIMIT = 5
#: Pause entre deux requêtes payantes, en secondes, tirée uniformément.
PAUSE_S = (1.5, 4.0)


def _gladia_text(result: dict) -> str:
    return " ".join(u["text"] for u in result["result"]["transcription"]["utterances"])


def _scribe_text(result: dict) -> str:
    return result.get("text") or " ".join(
        w["text"] for w in result.get("words", []) if w.get("type") == "word"
    )


def transcriber(engine: str):
    """``chemin wav 16 kHz -> texte`` pour un moteur, et s'il est payant."""
    if engine == "nemotron":
        from vocal_helper.nemotron_asr import NemotronOnnxAsr, resolve_graph

        asr = NemotronOnnxAsr(resolve_graph("int8"), providers=["CPUExecutionProvider"])
        return (lambda wav: asr.transcribe(_load(wav), SR).text), False

    from vocal_helper import asr_cloud

    if engine == "scribe-v3":
        return (
            lambda wav: _scribe_text(
                asr_cloud.elevenlabs_transcribe(audio=str(wav), diarize=False, model="scribe_v3")
            ),
            True,
        )
    model = engine.removeprefix("gladia-")
    return (
        lambda wav: _gladia_text(asr_cloud.gladia_transcribe(audio=str(wav), model=model))
    ), True


@click.command()
@click.option("--engines", "engine_names", default=",".join(ENGINES), show_default=True)
@click.option("--corpora", default="cv-fr,cv-en,bagarre-rich,ami,tv-fr", show_default=True)
@click.option("--limit", default=40, show_default=True, help="Fichiers par corpus.")
@click.option("--summary", "only_summary", is_flag=True, help="Résumer le JSON, sans appel.")
def main(engine_names: str, corpora: str, limit: int, only_summary: bool) -> None:
    """Chaque moteur sur chaque fichier ; JSON reprenable, arrêt au premier refus."""
    results = json.loads(OUT.read_text()) if OUT.exists() else {"rows": []}
    if not only_summary:
        done = {(r["corpus"], r["id"], r["engine"]) for r in results["rows"]}
        # Un fournisseur après l'autre : jamais deux serveurs payants en même temps.
        for engine in engine_names.split(","):
            run, billed = transcriber(engine)
            for name in corpora.split(","):
                cap = min(limit, TV_LIMIT) if name == "tv-fr" else limit
                for ident, path, reference, *crop in corpus(name, cap):
                    if (name, ident, engine) in done:
                        continue
                    with tempfile.TemporaryDirectory(prefix="voh-paid") as tmp:
                        # Tous les moteurs entendent le même wav 16 kHz mono, coupé
                        # comme la référence (dix minutes pour tv-fr).
                        audio = _load(path)
                        if crop:
                            audio = audio[: int(crop[0] * SR)]
                        wav = pathlib.Path(tmp) / f"{ident}.wav"
                        sf.write(wav, audio, SR)
                        t0 = time.perf_counter()
                        try:
                            text = run(wav)
                        except RuntimeError as refusal:
                            # Un refus (clé, quota, 429) arrête tout : la suite
                            # attendra une reprise, le registre garde ce qui est payé.
                            print(engine, name, ident, "refusé :", refusal, flush=True)
                            raise SystemExit(1) from refusal
                        elapsed = time.perf_counter() - t0
                    report = wer_report(reference, text)
                    row = {
                        "corpus": name,
                        "id": ident,
                        "engine": engine,
                        "seconds": round(len(audio) / SR, 2),
                        "elapsed_s": round(elapsed, 2),
                        "wer": report.get("wer"),
                        "ref_words": report.get("ref_words") or len(reference.split()),
                        "hypothesis": text[:2000],
                    }
                    results["rows"].append(row)
                    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
                    print(name, ident, engine, row["wer"], flush=True)
                    if billed:
                        time.sleep(random.uniform(*PAUSE_S))
    results["summary"] = summarize(results["rows"])
    OUT.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(json.dumps(results["summary"], indent=1, ensure_ascii=False))


def _pooled(rows: list[dict]) -> float | None:
    words = sum(r["ref_words"] for r in rows)
    return round(sum(r["wer"] * r["ref_words"] for r in rows) / words, 4) if words else None


def paired(rows: list[dict], a: str, b: str, draws: int = 5000) -> dict | None:
    """Écart de WER pondéré ``a − b`` sur les fichiers communs, intervalle à 95 %.

    Examples
    --------
    >>> rows = [
    ...     {"corpus": "c", "id": str(i), "engine": e, "wer": w, "ref_words": 10}
    ...     for i in range(4) for e, w in (("a", 0.1), ("b", 0.3))
    ... ]
    >>> paired(rows, "a", "b")["delta"]
    -0.2
    """
    by = {}
    for r in rows:
        if r["wer"] is not None:
            by.setdefault((r["corpus"], r["id"]), {})[r["engine"]] = r
    common = [(v[a], v[b]) for v in by.values() if a in v and b in v]
    if not common:
        return None
    words = np.array([ra["ref_words"] for ra, _ in common], dtype=float)
    err_a = np.array([ra["wer"] * ra["ref_words"] for ra, _ in common])
    err_b = np.array([rb["wer"] * ra["ref_words"] for ra, rb in common])
    delta = (err_a.sum() - err_b.sum()) / words.sum()
    picks = np.random.default_rng(0).integers(0, len(common), size=(draws, len(common)))
    boot = (err_a[picks].sum(1) - err_b[picks].sum(1)) / words[picks].sum(1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return {
        "files": len(common),
        "delta": round(float(delta), 4),
        "ci95": [round(float(low), 4), round(float(high), 4)],
        "better": int(sum(ra["wer"] < rb["wer"] for ra, rb in common)),
        "worse": int(sum(ra["wer"] > rb["wer"] for ra, rb in common)),
    }


def summarize(rows: list[dict]) -> dict:
    """WER par corpus et moteur, puis les paires, sur les corpus à vérité exacte."""
    out: dict = {"wer": {}, "paired": {}}
    for name in sorted({r["corpus"] for r in rows}):
        here = [r for r in rows if r["corpus"] == name and r["wer"] is not None]
        out["wer"][name] = {
            e: {"files": len(sub), "wer": _pooled(sub)}
            for e in ENGINES
            if (sub := [r for r in here if r["engine"] == e])
        }
    scored = [r for r in rows if r["corpus"] in SCORED]
    for i, a in enumerate(ENGINES):
        for b in ENGINES[i + 1 :]:
            if (result := paired(scored, a, b)) is not None:
                out["paired"][f"{a} − {b}"] = result
    return out


if __name__ == "__main__":
    main()
