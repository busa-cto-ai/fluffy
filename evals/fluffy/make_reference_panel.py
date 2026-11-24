"""Synthesize the three published review questions with Flite or OpenAI and preserve their endings."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from urllib.request import Request, urlopen

PANEL = (
    Path(__file__).resolve().parents[2] / "datasets/fluffy/evidence-panel/panel.json"
)
MODEL = "gpt-4o-mini-tts"
VOICE = "marin"
RATE_HZ = 24_000
SILENCE_SAMPLES = RATE_HZ  # One second of digital silence after the complete render.
INSTRUCTIONS = "Speak the question exactly as written in natural conversational English, as someone genuinely asking for information. Use a measured pace and a neutral, friendly tone. Enunciate the complete final word, allow its final consonant or vowel to finish naturally, then pause quietly."


def openai_pcm(text):
    key = os.environ["OPENAI_API_KEY"].strip()
    if not key or not key.isascii() or not all(33 <= ord(c) <= 126 for c in key):
        raise ValueError("Invalid OpenAI credential format")
    payload = {
        "model": MODEL,
        "voice": VOICE,
        "instructions": INSTRUCTIONS,
        "input": text,
        "response_format": "pcm",
    }
    request = Request(
        "https://api.openai.com/v1/audio/speech",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=60) as response:
            pcm = response.read()
    except (OSError, ValueError) as error:
        status = getattr(error, "code", None)
        raise RuntimeError(
            f"Speech request failed ({status or 'connection error'})"
        ) from None
    return pcm


def flite_pcm(text):
    # Give FFmpeg the complete utterance and drain the resampler to EOF.
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "question.txt").write_text(text + "\n")
        return subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "flite=textfile=question.txt:voice=slt",
                "-ar",
                str(RATE_HZ),
                "-ac",
                "1",
                "-f",
                "s16le",
                "pipe:1",
            ],
            cwd=tmp,
        )


def generate(out, engine):
    if out.exists():
        raise FileExistsError(f"Choose a new reference panel directory: {out}")
    cases = json.loads(PANEL.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        dest = Path(work) / "panel"
        dest.mkdir()
        records = []
        for case in cases:
            pcm = (openai_pcm if engine == "openai" else flite_pcm)(case["question"])
            if len(pcm) < RATE_HZ // 10 or len(pcm) % 2:
                raise ValueError("Incomplete renderer output")
            # Check the unpadded waveform before adding silence. A hard cut in
            # voiced audio must be investigated rather than concealed by padding.
            tail_peak = max(abs(x) for (x,) in struct.iter_unpack("<h", pcm[-960:]))
            if tail_peak > 328:
                raise ValueError(f"{case['wav']} ends above -40 dBFS before padding")
            rendered_samples = len(pcm) // 2
            pcm += bytes(SILENCE_SAMPLES * 2)
            path = dest / case["wav"]
            with wave.open(str(path), "wb") as w:
                w.setparams((1, 2, RATE_HZ, 0, "NONE", "PCM"))
                w.writeframes(pcm)
            records.append(
                {
                    "wav": path.name,
                    "text": case["question"],
                    "samples": len(pcm) // 2,
                    "rendered_samples": rendered_samples,
                    "raw_last_20ms_peak_pcm16": tail_peak,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        (dest / "panel.json").write_bytes(PANEL.read_bytes())
        (dest / "provenance.json").write_text(
            json.dumps(
                {
                    "provider": "OpenAI API" if engine == "openai" else "Flite",
                    "voice": VOICE if engine == "openai" else "slt",
                    **(
                        {"model_requested": MODEL, "instructions": INSTRUCTIONS}
                        if engine == "openai"
                        else {}
                    ),
                    "appended_silence_samples": SILENCE_SAMPLES,
                    "ai_generated": True,
                    "purpose": "listening_review",
                    "split": None,
                    "rate_hz": RATE_HZ,
                    "channels": 1,
                    "format": "PCM16",
                    "files": records,
                },
                indent=2,
            )
            + "\n"
        )
        dest.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--engine", choices=("openai", "flite"), default="openai")
    args = p.parse_args()
    generate(args.out, args.engine)
