"""Compose reserved same-referent user turns on the capture clock for Chromium."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import Admission
from src.codec import RATE

# AWB is excluded from training. Exact repeated labels and no-color turns are controls.
CASES = [
    ("red-to-blue", 0, 3),
    ("blue-to-red", 1, 2),
    ("red-to-red", 0, 2),
    ("blue-to-other", 1, 6),
    ("blue-alone", 5, None),
    ("quiet", None, None),
]


def build(data, out, expanded=False):
    out.mkdir(parents=True, exist_ok=False)
    rows = list(map(json.loads, (data / "manifest.jsonl").read_text().splitlines()))
    admitted = Admission()

    def speech(idx):
        row = rows[idx]
        admitted.source(data, row, {"input"}, {"test"})
        with wave.open(str(data / row["wav"])) as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        edge = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 128)
        return pcm[max(0, edge[0] - 480) : edge[-1] + 481]

    panel = []
    cases = CASES.copy()
    if expanded:
        cases += [
            ("fresh-blue-red", 10, 11),
            ("fresh-red-blue", 9, 12),
            ("fresh-other", 11, 13),
            ("red-alone", 9, None),
        ]
    for name, first, second in cases:
        parts = [np.zeros(RATE, dtype="<i2")]
        labels = []
        for idx in (first, second):
            if idx is not None:
                parts.append(speech(idx))
                parts.append(np.zeros(round(1.15 * RATE), dtype="<i2"))
                labels.append(rows[idx]["target"])
        parts.append(np.zeros(3 * RATE, dtype="<i2"))
        pcm = np.concatenate(parts)
        write_wav(out / (name + ".wav"), pcm)
        panel.append({"name": name, "duration": len(pcm) / RATE, "labels": labels})
    (out / "panel.json").write_text(json.dumps(panel, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--expanded", action="store_true")
    a = p.parse_args()
    build(a.data, a.out, a.expanded)
