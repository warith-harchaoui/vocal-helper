"""Couper un énoncé au mot quand la voix change : combien de mots changent de locuteur ?

Pourquoi cette mesure
---------------------
Les chemins hébergés confient « qu'est-ce qui a été dit ? » à un transcripteur et
« qui l'a dit ? » à un diariseur, puis :mod:`vocal_helper.fusion` recolle les deux.
Jusqu'ici, un énoncé entier recevait le locuteur qui en occupait la plus grande part,
et les mots du locuteur minoritaire partaient sous le mauvais nom. Depuis, chaque
mot prend le locuteur qu'il recouvre le plus, et l'énoncé est coupé là où ce
locuteur change, sauf pour une série plus courte que ``min_words`` mots, prise pour
de la dérive d'horodatage.

Le banc, sans audio ni appel payant
-----------------------------------
La vérité vient des huit réunions AMI de la tranche de développement : chaque mot y
porte son locuteur et ses horodatages, annotés à la main. Deux simulations
l'encadrent, pour isoler la fusion de tout le reste.

- Le **transcripteur** simulé est aveugle aux locuteurs. Il reçoit tous les mots,
  horodatages décalés d'un retard constant plus un bruit gaussien par mot, et ferme
  un énoncé sur une pause d'au moins ``--pause`` secondes ou au bout de
  ``--max-utt`` secondes. Ses mots sont exacts, si bien que la WDER ne mesure que
  l'attribution.
- Le **diariseur** simulé est parfait : les mots de référence d'un même locuteur,
  regroupés quand moins de 0,3 s les sépare. Ses propres erreurs relèvent d'une autre
  étude.

La métrique est :func:`vocal_helper.bench.wder`, la part des mots reconnus rangés
sous le mauvais locuteur. Le DER, qui compte des secondes, ne verrait presque rien.

Résultat (2026-12-05, 8 réunions, 32 562 mots, 3 tirages, pause 0,5 s)
----------------------------------------------------------------------
WDER médiane :

    retard     σ    entier   coupe_1   coupe_2   coupe_3
       0.0   0.0    0.2620    0.1223    0.1323    0.1353
       0.0   0.1    0.2557    0.1286    0.1329    0.1355
       0.0   0.2    0.2428    0.1369    0.1383    0.1420
       0.0   0.3    0.2294    0.1421    0.1458    0.1493
       0.2   0.1    0.2560    0.1318    0.1326    0.1343

La coupe au mot divise par deux les mots rangés sous le mauvais locuteur, quelle que
soit la dérive. La coupe à un mot gagne au plus 0,4 point sur la coupe à deux, mais
elle multiplie le nombre de lignes par 1,68 au lieu de 1,41 (σ = 0,2 s) : la plupart
de ces lignes en plus tiennent en un seul mot. D'où ``MIN_RUN_WORDS = 2``.

Le plancher d'environ 0,12, sans dérive et avec un diariseur parfait, ne vient pas de
l'ordre des mots (un oracle donne 0). Il vient de la parole superposée : 28 % des
mots AMI tombent sous le segment d'un autre locuteur, et l'attribution par
recouvrement se trompe sur environ 12,5 % des mots. Départager les égalités au
profit du segment le plus court, celui de l'interjection, ramène cette erreur par mot
à 9,4 % (ES2011a) et 10,4 % (TS3004b) ; piste non livrée, car mesurée sur ce seul
diariseur parfait.

Limite connue : sur la parole superposée, les deux flux aplatis n'entrelacent pas
les voix dans le même ordre. L'alignement compte alors une partie de l'écart comme
erreur de transcription, et cette part est la même pour toutes les variantes.

Usage
-----
    python studies/fusion_word_cut.py            # $VH_AMI_ROOT, sinon data/ami/dev-slice
"""

from __future__ import annotations

import json
import pathlib
import random
import statistics
import sys

import click

from vocal_helper import bench
from vocal_helper.fusion import relabel_utterances

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _paths import ami_root  # noqa: E402

#: Écart en deçà duquel deux mots d'un même locuteur forment un seul segment du
#: diariseur simulé, comme dans les autres études sur AMI.
BRIDGE_S = 0.3

#: Variantes de fusion : ``None`` est l'ancienne règle, l'énoncé entier au locuteur
#: majoritaire ; un entier est le ``min_words`` de la coupe au mot.
VARIANTS: dict[str, int | None] = {"entier": None, "coupe_1": 1, "coupe_2": 2, "coupe_3": 3}

#: Dérives testées : (retard constant, écart type du bruit par mot), en secondes.
DRIFTS = [(0.0, 0.0), (0.0, 0.1), (0.0, 0.2), (0.0, 0.3), (0.2, 0.1)]


def read_words(rttm: pathlib.Path) -> list[tuple[float, float, str, str]]:
    """``(t0, t1, locuteur, mot)`` d'un RTTM par mot, triés dans le temps."""
    words = []
    for line in rttm.read_text().splitlines():
        parts = line.split()
        if len(parts) < 10 or parts[0] != "SPEAKER":
            continue
        t0, dur = float(parts[3]), float(parts[4])
        words.append((t0, t0 + dur, parts[7], parts[9]))
    return sorted(words)


def reference_turns(words) -> list[dict]:
    """Mots consécutifs d'un même locuteur réunis en tours, pour la WDER."""
    turns: list[dict] = []
    for t0, t1, spk, word in words:
        if turns and turns[-1]["speaker"] == spk:
            turns[-1]["text"] += " " + word
            turns[-1]["t1"] = t1
        else:
            turns.append({"speaker": spk, "t0": t0, "t1": t1, "text": word})
    return turns


def diar_segments(words) -> list[dict]:
    """Le diariseur parfait : les mots de chaque locuteur, pontés sous ``BRIDGE_S``."""
    last: dict[str, dict] = {}
    segments: list[dict] = []
    for t0, t1, spk, _word in words:
        seg = last.get(spk)
        if seg is not None and t0 - seg["end"] <= BRIDGE_S:
            seg["end"] = max(seg["end"], t1)
        else:
            seg = {"start": t0, "end": t1, "speaker": spk}
            segments.append(seg)
            last[spk] = seg
    return segments


def transcribe(words, *, lag: float, sigma: float, pause: float, max_utt: float, rng):
    """Le transcripteur aveugle aux locuteurs : mots décalés, énoncés fermés sur les pauses."""
    drifted = []
    for t0, t1, _spk, word in words:
        shift = lag + rng.gauss(0.0, sigma)
        drifted.append((t0 + shift, t1 + shift, word))
    drifted.sort()
    utterances: list[dict] = []
    current: list[tuple[float, float, str]] = []
    for w in drifted:
        if current and (w[0] - current[-1][1] >= pause or w[1] - current[0][0] > max_utt):
            utterances.append(current)
            current = []
        current.append(w)
    if current:
        utterances.append(current)
    return [
        {
            "t0": u[0][0],
            "t1": u[-1][1],
            "speaker": "?",
            "text": " ".join(w for _a, _b, w in u),
            "words": u,
            "language": "en",
        }
        for u in utterances
    ]


@click.command()
@click.option(
    "--ami",
    type=click.Path(path_type=pathlib.Path),
    default=None,
    help="Tranche AMI, un dossier par réunion avec words.rttm (défaut : $VH_AMI_ROOT).",
)
@click.option("--pause", default=0.5, show_default=True, help="Pause qui ferme un énoncé (s).")
@click.option("--max-utt", default=20.0, show_default=True, help="Durée maximale d'un énoncé (s).")
@click.option("--seeds", default=3, show_default=True, help="Tirages du bruit par condition.")
@click.option(
    "--output",
    type=click.Path(path_type=pathlib.Path),
    default=pathlib.Path(__file__).with_suffix(".json"),
    show_default=True,
)
def main(ami, pause, max_utt, seeds, output) -> None:
    root = ami or ami_root()
    meetings = sorted(d for d in root.iterdir() if (d / "words.rttm").exists())
    if not meetings:
        raise SystemExit(f"aucune réunion avec words.rttm sous {root}")

    rows = []
    for meeting in meetings:
        words = read_words(meeting / "words.rttm")
        ref, segs = reference_turns(words), diar_segments(words)
        for lag, sigma in DRIFTS:
            for seed in range(seeds):
                utts = transcribe(
                    words,
                    lag=lag,
                    sigma=sigma,
                    pause=pause,
                    max_utt=max_utt,
                    rng=random.Random(seed),
                )
                for name, min_words in VARIANTS.items():
                    hyp = relabel_utterances(
                        utts, segs, min_words=min_words if min_words is not None else 10**9
                    )
                    score = bench.wder(ref, hyp)
                    rows.append(
                        {
                            "meeting": meeting.name,
                            "lag": lag,
                            "sigma": sigma,
                            "seed": seed,
                            "variant": name,
                            "wder": score["wder"],
                            "aligned_words": score["aligned_words"],
                            "n_utterances": len(utts),
                            "n_rows": len(hyp),
                        }
                    )
        click.echo(f"{meeting.name}: {len(words)} mots", err=True)

    summary = []
    click.echo(
        f"\nWDER médiane sur {len(meetings)} réunions AMI × {seeds} tirages "
        f"(pause {pause} s, énoncé ≤ {max_utt} s)\n"
    )
    click.echo(f"{'retard':>7} {'σ':>5} " + " ".join(f"{v:>9}" for v in VARIANTS))
    for lag, sigma in DRIFTS:
        cells = {}
        for name in VARIANTS:
            values = [
                r["wder"]
                for r in rows
                if r["lag"] == lag and r["sigma"] == sigma and r["variant"] == name
            ]
            cells[name] = round(statistics.median(values), 4)
        summary.append({"lag": lag, "sigma": sigma, **cells})
        click.echo(f"{lag:>7.1f} {sigma:>5.1f} " + " ".join(f"{cells[v]:>9.4f}" for v in VARIANTS))

    output.write_text(
        json.dumps(
            {"pause": pause, "max_utt": max_utt, "seeds": seeds, "summary": summary, "rows": rows},
            indent=1,
        )
    )
    click.echo(f"\n→ {output}", err=True)


if __name__ == "__main__":
    main()
