"""Synthesize the three published review questions with the OpenAI speech API."""

import argparse
import hashlib
import json
import os
import tempfile
import wave
from pathlib import Path
from urllib.request import Request, urlopen

PANEL = Path(__file__).resolve().parents[1] / "datasets/evidence-panel/panel.json"
MODEL = "gpt-4o-mini-tts"
VOICE = "marin"
INSTRUCTIONS = "Speak the question exactly as written in natural conversational English, as someone genuinely asking for information. Use an ordinary pace and a neutral, friendly tone."


def generate(out):
    if out.exists():
        raise FileExistsError(f"Choose a new reference panel directory: {out}")
    key = os.environ["OPENAI_API_KEY"].strip()
    if not key or not key.isascii() or not all(33 <= ord(c) <= 126 for c in key):
        raise ValueError("Invalid OpenAI credential format")
    cases = json.loads(PANEL.read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        dest = Path(work) / "panel"
        dest.mkdir()
        records = []
        for case in cases:
            payload = {
                "model": MODEL,
                "voice": VOICE,
                "instructions": INSTRUCTIONS,
                "input": case["question"],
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
            if len(pcm) < 2 or len(pcm) % 2:
                raise ValueError("Invalid 24 kHz PCM response")
            path = dest / case["wav"]
            with wave.open(str(path), "wb") as w:
                w.setparams((1, 2, 24000, 0, "NONE", "PCM"))
                w.writeframes(pcm)
            records.append(
                {
                    "wav": path.name,
                    "text": case["question"],
                    "samples": len(pcm) // 2,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        (dest / "panel.json").write_bytes(PANEL.read_bytes())
        (dest / "provenance.json").write_text(
            json.dumps(
                {
                    "provider": "OpenAI API",
                    "model_requested": MODEL,
                    "voice": VOICE,
                    "instructions": INSTRUCTIONS,
                    "ai_generated": True,
                    "purpose": "listening_review",
                    "split": None,
                    "rate_hz": 24000,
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
    generate(p.parse_args().out)
