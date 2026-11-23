"""Render and read synthetic voices for the synchronized pilot fixtures."""

import subprocess
import wave
from pathlib import Path

import numpy as np
import torch

RATE = 24_000
FRAME = 960  # Preserve the 40 ms padding used to construct the original fixtures.
VOICES = Path(__file__).resolve().parents[1] / "datasets/voices"


def utterance(text, voice):
    path = VOICES / voice / f"{text}.wav"
    if voice in ("echo", "nova", "alloy"):
        with wave.open(str(path)) as f:
            if f.getparams()[:3] != (1, 2, RATE):
                raise ValueError(f"Expected mono 24 kHz PCM16 at {path}")
            raw = f.readframes(f.getnframes())
    else:
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"flite=text={text}:voice={voice}",
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-f",
                "s16le",
                "pipe:1",
            ]
        )
    pcm = np.frombuffer(raw, dtype="<i2")
    active = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 100)
    pcm = pcm[max(0, active[0] - 160) : active[-1] + 161]
    return torch.from_numpy(np.pad(pcm, (0, -len(pcm) % FRAME)).copy()).view(-1, FRAME)


def wav(path, frames):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        f.writeframes(torch.stack(frames).numpy().astype("<i2").tobytes())
