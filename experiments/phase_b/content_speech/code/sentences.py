"""Build a frozen factorial split and aligned, continuous SLT training utterances."""

import argparse
import itertools
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from experiments.phase_b.neural_speech.code.teacher import Teacher
from src.codec import FRAME, RATE

from .prepare import EXPERIMENT, PANEL

CONNECTED = EXPERIMENT / "data/connected"
WORDS = [
    "please",
    "move",
    "find",
    "bring",
    "push",
    "the",
    "red",
    "blue",
    "green",
    "yellow",
    "box",
    "lamp",
    "button",
    "light",
]


def split_panel():
    existing = json.loads(PANEL.read_text())
    used = {s.lower() for s in existing["development"] + existing["test"]}
    panel = {
        "language": "en",
        "voice": "flite/slt",
        "train_words": WORDS,
        "train": [],
        "development": [],
        "test": [],
        "reference": "Keep the light blue",
    }
    for v, c, n in itertools.product(range(4), repeat=3):
        # Hold the entire verb/color/noun combination out across both polite forms.
        index = (v + c + n) % 4
        split = "train" if index else ("development" if (v + n) % 2 else "test")
        for prefix in ("", "please "):
            phrase = f"{prefix}{WORDS[v + 1]} the {WORDS[c + 6]} {WORDS[n + 10]}"
            if phrase not in used:
                panel[split].append(phrase.capitalize())
    return panel


def render(teacher, phrase, path):
    segments, pcm, rate = teacher.render(phrase + ".")
    data = subprocess.check_output(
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
        input=pcm.numpy().astype("<i2").tobytes(),
    )
    raw = np.frombuffer(data, dtype="<i2")
    words = phrase.lower().split()
    # Frames through the last phone belong to their aligned word. Include natural
    # onset silence on word one and two release ticks on the final word.
    ends = []
    for word in words:
        seconds = max(end for name, _, end in segments if name == word)
        ends.append(max((ends[-1] if ends else 0) + 1, round(seconds * RATE / FRAME)))
    ends[-1] += 2
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        wav.writeframes(raw.tobytes() + bytes(RATE))
    if ends[-1] * FRAME > len(raw) + RATE // 2:
        raise ValueError("Speech alignment extends beyond source")
    return ends


def build(out):
    panel = json.loads((CONNECTED / "panel.json").read_text())
    if panel != split_panel():
        raise ValueError("Connected split differs from frozen design")
    out.mkdir(parents=True, exist_ok=True)
    teacher = Teacher()
    rows = []
    for i, text in enumerate(panel["train"]):
        path = out / f"train-{i:03}.wav"
        rows.append(
            {
                "session_id": f"slt-connected-{i:03}",
                "text": text,
                "wav": path.name,
                "ends": render(teacher, text, path),
            }
        )
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
