"""Pair the four curricula on the same utterances and prepare a level-matched voice review."""

import argparse
from pathlib import Path

import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash

from .acoustic_code_review import blind_comparison
from .corpus import ROOT, write_json
from .listener_review import read
from .minute_curriculum_data import FRESH, design
from .minute_curriculum_eval import checkpoint
from .minute_curriculum_fit import ARMS, PARENT
from .reasoning_data import BASE
from .schedule_voice_eval import decode
from .schedule_voice_review import compare_calls
from .voice import Speaker
from .voice_text import reply


def compare(run):
    reports = {
        arm: read(ROOT / f"results/minute-curriculum-clocks-{arm}.json")
        for arm in ("start", *ARMS)
    }
    differences = {}
    for before, after in (
        ("grid", "minutes"),
        ("language", "combined"),
        ("grid", "language"),
        ("minutes", "combined"),
    ):
        metrics = {}
        for group, old in reports[before]["trials"].items():
            new = reports[after]["trials"][group]
            if [(v["text"], v["reference"]) for v in old] != [
                (v["text"], v["reference"]) for v in new
            ]:
                raise ValueError("Different comparison utterances")
            metrics[group] = {
                k: {
                    "gained": sum(
                        b[k] and not a[k] for a, b in zip(old, new, strict=True)
                    ),
                    "lost": sum(
                        a[k] and not b[k] for a, b in zip(old, new, strict=True)
                    ),
                }
                for k in ("values", "exact")
            }
        differences[before + "_to_" + after] = metrics
    scores = {}
    for arm in ARMS:
        if file_hash(checkpoint(run, arm)) != reports[arm]["provenance"]["voice"]:
            raise ValueError("Voice report checkpoint differs")
        offgrid = read(ROOT / f"results/schedule-voice-minutes-{arm}.json")
        transfer = read(ROOT / f"results/schedule-voice-transfer-{arm}.json")
        if {offgrid["provenance"]["voice"], transfer["inputs"]["voice"]} != {
            reports[arm]["provenance"]["voice"]
        }:
            raise ValueError("Voice differs across evaluation panels")
        scores[arm] = {
            "clock_scores": reports[arm]["scores"],
            "matched_minutes": offgrid["counts"]["clauses"],
            "conversation": transfer["scores"],
        }
    matched = compare_calls(PARENT.parents[1], other_run=run, challenger="combined")
    write_json(
        ROOT / "results/minute-curriculum-comparison.json",
        {
            "scores": scores,
            "paired": differences,
            "replays_against_candidate_05": matched,
        },
    )


@torch.inference_mode()
def listen(run, device):
    # Use the earlier roughness anchors and one new minute, selected independently of ASR.
    case = next((f, v) for f, v in design()[FRESH] if v.endswith(":16"))
    words = (
        "I can check the room number.",
        "Please use room three eight six.",
        reply(*case),
    )
    released = BASE / "voice.pt"
    combined = checkpoint(run, "combined")
    sources = []
    for label, weights in (("released", released), ("combined", combined)):
        speaker = Speaker(weights, device, codec_weights=BASE / "mimi.safetensors")
        folder = run / "review-audio" / label
        folder.mkdir(parents=True, exist_ok=True)
        group = []
        for i, phrase in enumerate(words):
            wav = folder / f"{i}.wav"
            write_wav(wav, decode(speaker, speaker.prepare(phrase)))
            group.append((folder, {"wav": wav.name, "sha256": file_hash(wav)}))
        sources.append(group)
    blind_comparison(
        run,
        list(zip(words, *sources, strict=True)),
        file_hash(released),
        file_hash(combined),
        9463,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("part", choices=("compare", "listen"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.part == "listen":
        listen(a.run, a.device)
    else:
        compare(a.run)
