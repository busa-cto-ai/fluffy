"""Render the fixed synthetic speech panel for offline replay."""

import json
import wave
from pathlib import Path

from openai import OpenAI

from experiments.audio import RATE

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    spec = json.loads((DATA / "panel.json").read_text())
    client = OpenAI(timeout=60)
    for voice in spec["voices"]:
        folder = DATA / voice
        folder.mkdir(exist_ok=True)
        for key, text in spec["clips"].items():
            path = folder / f"{key}.wav"
            if path.exists():
                continue
            pcm = client.audio.speech.create(
                model="tts-1", voice=voice, input=text, response_format="pcm"
            ).read()
            if not pcm or len(pcm) % 2:
                raise ValueError("Expected PCM16")
            tmp = path.with_suffix(".tmp")
            with wave.open(str(tmp), "wb") as dest:
                dest.setparams((1, 2, RATE, 0, "NONE", "PCM"))
                dest.writeframes(pcm)
            tmp.replace(path)


if __name__ == "__main__":
    main()
