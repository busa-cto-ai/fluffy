"""Render the fixed English word inventory with the local SLT teacher."""

import argparse
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

from src.codec import FRAME, RATE

EXPERIMENT = Path(__file__).resolve().parents[1]
PANEL = EXPERIMENT / "data/panel.json"


def reference(text, path):
    # All callers use reviewed English words or sentences from the checked-in panel.
    if not all(w.isascii() and w.isalpha() for w in text.split()):
        raise ValueError("Expected English words")
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"flite=text='{text}.':voice=slt",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    )
    samples = np.frombuffer(data, dtype="<i2")
    active = np.flatnonzero(abs(samples.astype(np.int32)) > 32)
    if not active.size:
        raise ValueError(f"Silent teacher recording for {text}")
    start = max(0, active[0] - RATE // 50)
    # Preserve the release and use the remaining source silence to flush Mimi.
    stop = min(len(samples), active[-1] + RATE // 12 + 1)
    pcm = np.pad(samples[start:stop], (RATE // 50, RATE // 2))
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        handle.writeframes(pcm.astype("<i2").tobytes())
    return (int(active[-1]) - start + RATE // 50 + 1 + RATE // 7 + FRAME - 1) // FRAME


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    panel = json.loads(PANEL.read_text())
    rows = []
    for word in panel["train_words"]:
        path = out / f"{word}.wav"
        ticks = reference(word.capitalize(), path)
        rows.append(
            {
                "session_id": f"slt-content-{word}",
                "word": word,
                "wav": path.name,
                "spoken_ticks": int(ticks),
            }
        )
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
