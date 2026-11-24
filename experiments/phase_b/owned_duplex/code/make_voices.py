"""Optional one-time rendering of synthetic keyword recordings for the speech pilot."""

import wave
from pathlib import Path

from openai import OpenAI

from experiments.audio import RATE

DEST = Path(__file__).resolve().parents[1] / "data/voices"


def render(client, path, voice, word):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=word.capitalize() + ".",
        response_format="pcm",
    ).read()
    if not pcm or len(pcm) % 2:
        raise ValueError("Invalid synthetic audio")
    temp = path.with_suffix(".tmp")
    with wave.open(str(temp), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        out.writeframes(pcm)
    temp.replace(path)
    print(path.name, voice, flush=True)


def main():
    client = OpenAI(timeout=60)
    for voice in ("nova", "echo", "alloy"):
        for word in ("alpha", "bravo", "hello", "thanks"):
            render(client, DEST / voice / f"{word}.wav", voice, word)


if __name__ == "__main__":
    main()
