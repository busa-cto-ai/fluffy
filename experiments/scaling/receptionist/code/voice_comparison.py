"""Build a randomized, level-matched listening panel from two development renderers."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav

from .corpus import write_json
from .voice import read_pcm


def write_at_matched_level(source, path):
    signal = read_pcm(source).astype(np.float64)
    # Apply a constant gain to each entire file. Preserve within-sentence
    # dynamics and leave headroom for the waveform's original peaks.
    active = signal[np.abs(signal) > 150]
    if not len(active):
        raise ValueError(f"Silent comparison source {source}")
    rms = np.sqrt(np.mean(active**2))
    gain = min(3000 / max(rms, 1), 31000 / max(np.abs(signal).max(), 1))
    pcm = np.rint(signal * gain).astype("<i2")
    write_wav(path, pcm)
    return float(gain)


def panel(old, candidate, dest, seed):
    def load(directory):
        report = json.loads((directory / "report.json").read_text())
        if report["split"] != "development":
            raise ValueError("Use development audio for iterative listening")
        return report, {r["text"]: r["conditions"] for r in report["phrases"]}

    original, before = load(old)
    new, after = load(candidate)
    if original["voice_sha256"] == new["voice_sha256"]:
        raise ValueError("Expected different renderers")
    dest.mkdir(parents=True, exist_ok=False)
    # One previously rejected line, one other field, and one room number. Choose
    # independently of the recognizer. No reference transcripts in filenames.
    probes = (
        "We open at nine ten a.m.",
        "We close at seven forty a.m.",
        "Please use room one zero two.",
    )
    if not all(text in before and text in after for text in probes):
        raise ValueError("Required blind development probes missing from input runs")
    rng = random.Random(seed)
    key = []
    for index, text in enumerate(probes, 1):
        choices = [
            ("original", old / before[text]["generated"]["wav"]),
            ("candidate", candidate / after[text]["generated"]["wav"]),
            ("codec", candidate / after[text]["codec"]["wav"]),
        ]
        rng.shuffle(choices)
        for letter, (mode, source) in zip("ABC", choices, strict=True):
            path = dest / f"{index}{letter}.wav"
            gain = write_at_matched_level(source, path)
            key.append(
                {
                    "clip": path.name,
                    "condition": mode,
                    "text": text,
                    "gain": float(gain),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    write_json(
        dest.parent / (dest.name + "-key.json"),
        {
            "original": original["voice_sha256"],
            "candidate": new["voice_sha256"],
            "seed": seed,
            "clips": key,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("old", "candidate", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    panel(a.old, a.candidate, a.dest, a.seed)
