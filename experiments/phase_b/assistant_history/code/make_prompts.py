"""Render and retain the four held-out synthetic voice recordings once."""
import json
import wave
from pathlib import Path

from openai import OpenAI

from experiments.audio import RATE

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    split = json.loads((DATA / "split.json").read_text())
    client = OpenAI()
    for voice, template in split["evaluation"]:
        for word in split["words"]:
            dest = DATA / f"{voice}-{word}.wav"
            if dest.exists():
                continue
            result = client.audio.speech.create(model=split["tts_model"], voice=voice,
                                                input=template.format(word), response_format="pcm")
            pcm = result.read()
            if not pcm or len(pcm) % 2:
                raise ValueError("Expected nonempty PCM16")
            temp = dest.with_suffix(".tmp")
            with wave.open(str(temp), "wb") as wav:
                wav.setparams((1, 2, RATE, 0, "NONE", "PCM"))
                wav.writeframes(pcm)
            temp.replace(dest)
            print(dest.name, flush=True)


if __name__ == "__main__":
    main()
