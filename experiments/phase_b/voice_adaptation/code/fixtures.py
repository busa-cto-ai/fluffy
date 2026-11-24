"""Render the fixed split with FFmpeg Flite and encode synchronized tracks."""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from experiments.phase_a.mimi_codec.code.codec import FRAME, RATE

SPLIT = Path(__file__).resolve().parents[1] / "data/split.json"
EVAL_TICKS = 100


def synthesize(voice, text):
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        f"flite=text={text}:voice={voice}", "-ar", str(RATE), "-ac", "1",
        "-f", "s16le", "pipe:1",
    ])
    return np.frombuffer(raw, dtype="<i2")


def encode(codec, pcm):
    samples = torch.from_numpy(pcm.astype(np.float32) / 32768)
    with codec.stream():
        return torch.cat([codec.model.encode(frame[None, None]) for frame in samples.split(FRAME)], -1)


def prepare(codec):
    split = json.loads(SPLIT.read_text())
    train, evaluation = [], []
    for group in ("train", "evaluation"):
        for voice, template in split[group]:
            for word in split["answers"]:
                prompt = template.format(word)
                pcm = synthesize(voice, prompt)
                if group == "evaluation":
                    track = np.zeros(EVAL_TICKS * FRAME, dtype="<i2")
                    if len(pcm) > len(track) - 3 * RATE:
                        raise ValueError("Held-out input leaves too little time for a reply")
                    track[:len(pcm)] = pcm
                    case = dict(id=f"{voice}-{word}", voice=voice, prompt=prompt, expected=word,
                                input_pcm_sha256=hashlib.sha256(track.tobytes()).hexdigest(),
                                prompt_samples=len(pcm))
                    evaluation.append((case, encode(codec, track)))
                    continue
                reply = synthesize(split["assistant_voice"], word)
                start = ((len(pcm) + FRAME - 1) // FRAME + 2) * FRAME
                ticks = (start + len(reply) + FRAME - 1) // FRAME + 5
                user = np.zeros(ticks * FRAME, dtype="<i2")
                assistant = np.zeros_like(user)
                user[:len(pcm)] = pcm
                assistant[start:start + len(reply)] = reply
                active = np.abs(assistant.astype(np.int32)).reshape(-1, FRAME).max(axis=1) >= 128
                onset = int(np.flatnonzero(active)[0])
                train.append((word, onset, torch.cat([encode(codec, assistant), encode(codec, user)], 1)))
    return train, evaluation
