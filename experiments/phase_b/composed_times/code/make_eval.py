"""Render the fixed evaluation voice once. The WAVs are used only in evaluation."""

import json
from pathlib import Path

from openai import OpenAI

from experiments.phase_b.owned_duplex.code.make_voices import render

if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "data"
    split = json.loads((data / "split.json").read_text())
    client = OpenAI(timeout=60)
    voice = split["fresh_voice"]
    for word in split["fresh_questions"]:
        render(client, data / voice / f"{word}.wav", voice, word)

    panel = json.loads((data / "gate_panel.json").read_text())
    voice = panel["confirmation_voice"]
    for word in panel["confirmation_words"]:
        render(client, data / voice / f"{word}.wav", voice, word)
