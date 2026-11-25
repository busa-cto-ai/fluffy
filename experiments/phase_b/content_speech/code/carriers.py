"""Extract aligned SLT word targets from running English speech before fitting."""

import argparse
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from experiments.phase_b.neural_speech.code.teacher import Teacher
from src.codec import FRAME, RATE

from .prepare import EXPERIMENT, PANEL


def build(out, isolated=False):
    out.mkdir(parents=True, exist_ok=True)
    panel = json.loads(PANEL.read_text())
    sentences = json.loads((EXPERIMENT / "data/carriers.json").read_text())
    if {s.lower() for s in sentences} & {
        s.lower() for s in panel["development"] + panel["test"]
    }:
        raise ValueError("A carrier sentence overlaps an evaluation phrase")
    if isolated:
        sentences = panel["train_words"]
    source = "aligned" if isolated else "carrier"
    teacher = Teacher()
    rows = {}
    for sentence in sentences:
        segments, pcm, rate = teacher.render(sentence + ".")
        for word in sentence.lower().split():
            if word not in panel["train_words"] or word in rows:
                continue
            indices = [i for i, (name, _, _) in enumerate(segments) if name == word]
            if not indices or indices != list(range(min(indices), max(indices) + 1)):
                raise ValueError(
                    f"Ambiguous segment alignment for {word} in {sentence}"
                )
            start = segments[indices[0] - 1][2] if indices[0] else 0
            end = segments[indices[-1]][2]
            if isolated:
                start = max(0, start - 0.025)
                end += 0.035
            samples = pcm[round(start * rate) : round(end * rate)].numpy().astype("<i2")
            converted = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    str(rate),
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                    "-ar",
                    str(RATE),
                    "-f",
                    "s16le",
                    "pipe:1",
                ],
                input=samples.tobytes(),
            )
            samples = np.frombuffer(converted, dtype="<i2").copy()
            fade = min(RATE // 250, len(samples) // 2)
            ramp = np.linspace(0, 1, fade)
            samples[:fade] = (samples[:fade] * ramp).astype("<i2")
            samples[-fade:] = (samples[-fade:] * ramp[::-1]).astype("<i2")
            # One frame-aligned output slot per word. The final tick carries its release.
            padded = np.pad(samples, (0, RATE // 2))
            path = out / f"{word}.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
                wav.writeframes(padded.tobytes())
            rows[word] = {
                "session_id": f"slt-{source}-{word}",
                "word": word,
                "wav": path.name,
                "carrier": sentence,
                "spoken_ticks": (len(samples) + 239 + FRAME) // FRAME,
            }
    (out / "manifest.jsonl").write_text(
        "".join(json.dumps(rows[w]) + "\n" for w in panel["train_words"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--isolated", action="store_true", help="Trim aligned isolated pronunciations"
    )
    args = parser.parse_args()
    build(args.out, args.isolated)
