"""Build paired 24 kHz dialogues for the Fluffy 0.2 no-tool capability test."""

import argparse
import json
import subprocess
import tempfile
import wave
from functools import cache
from pathlib import Path

import numpy as np

from src.prepare import FRAME, RATE, prepare

# Assign voices and wording before producing any counterfactual pair.
SPLITS = {
    "train": (
        ("kal", "rms"),
        (
            ("chosen", "My chosen color is {}.", "Which color did I choose?"),
            ("pick", "I pick {}.", "Tell me my color."),
        ),
    ),
    "heldout": (
        ("awb",),
        (
            ("remember", "Please remember {}.", "What was my choice?"),
            ("favorite", "My favorite color is {}.", "Can you repeat it?"),
        ),
    ),
}
COLORS = ("red", "blue")
ASSISTANT = "slt"


@cache
def speech(voice, text):
    # Read literal text from a file so punctuation is preserved by FFmpeg.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "words.txt"
        path.write_text(text)
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"flite=textfile={path}:voice={voice}",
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
    voiced = np.flatnonzero(np.abs(pcm.astype(np.int32)) > 100)
    if not len(voiced):
        raise ValueError(f"Empty synthesis for {voice} {text}")
    return pcm[max(0, voiced[0] - 160) : voiced[-1] + 161]


def ticks(pcm):
    return (len(pcm) + FRAME - 1) // FRAME


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        f.writeframes(pcm.astype("<i2", copy=False).tobytes())


def answer_pairs(voice, families, *, gap_ticks=2):
    for i, (family, template, question) in enumerate(families):
        pre = [speech(voice, template.format(c)) for c in COLORS]
        tail = speech(voice, question)
        answers = [speech(ASSISTANT, c.capitalize() + ".") for c in COLORS]
        start = 2 + i
        tail_start = start + max(map(ticks, pre)) + gap_ticks
        end = tail_start + ticks(tail)
        response = end + 3
        length = response + max(map(ticks, answers)) + 12
        for color, prompt, reply in zip(COLORS, pre, answers, strict=True):
            user = np.zeros(length * FRAME, dtype="<i2")
            assistant = np.zeros_like(user)
            user[start * FRAME : start * FRAME + len(prompt)] = prompt
            user[tail_start * FRAME : tail_start * FRAME + len(tail)] = tail
            assistant[response * FRAME : response * FRAME + len(reply)] = reply
            yield family, color, user, assistant, response, ticks(reply), end


def build_split(out, split, voices, families):
    dest = out / split
    dest.mkdir()
    rows = []

    def save(name, voice, family, user, assistant, intervals, color, end):
        write_wav(dest / f"{name}-user.wav", user)
        write_wav(dest / f"{name}-assistant.wav", assistant)
        rows.append(
            {
                "session_id": name,
                "speaker": voice,
                "family": family,
                "expected": color,
                "prompt_end_tick": end,
                "user_wav": f"{name}-user.wav",
                "assistant_wav": f"{name}-assistant.wav",
                "role": {"version": 1, "instruction": "", "concepts": ""},
                "pack": {"scope": "b1", "documents": []},
                "actions": [],
                "events": [],
                "speech_intervals": intervals,
            }
        )

    for voice in voices:
        for family, color, user, assistant, response, duration, end in answer_pairs(
            voice, families
        ):
            save(
                f"{voice}-{family}-{color}",
                voice,
                family,
                user,
                assistant,
                [[response, response + duration]],
                color,
                end,
            )
        # A user speaks without asking a question. Include a pure silence control too.
        note = "Give me a moment." if split == "train" else "I am still thinking."
        pcm = speech(voice, note)
        n = ticks(pcm) + 16
        user = np.zeros(n * FRAME, dtype="<i2")
        user[2 * FRAME : 2 * FRAME + len(pcm)] = pcm
        save(
            f"{voice}-listen",
            voice,
            f"listen-{split}",
            user,
            np.zeros_like(user),
            [],
            None,
            ticks(pcm) + 2,
        )
    n = 24 if split == "train" else 31
    quiet = np.zeros(n * FRAME, dtype="<i2")
    save(f"silence-{split}", None, f"silence-{split}", quiet, quiet, [], None, 0)
    path = dest / "manifest.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    encoded = dest / "codec"
    encoded.mkdir()
    prepare(path, encoded, "cpu")
    print(f"{split}: {len(rows)} paired sessions", flush=True)


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    for split, (voices, families) in SPLITS.items():
        build_split(out, split, voices, families)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    build(p.parse_args().out)
