"""Generate English acoustic questions and single-SLT-voice grounded answer targets."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import speech, write_wav
from experiments.phase_b.content_speech.code.prepare import reference
from src.codec import RATE

ROOT = Path(__file__).resolve().parents[1]
NOTES = json.loads((ROOT / "data/notes.json").read_text())
TOPICS = tuple(NOTES)
INTENTS = (*TOPICS, "repeat", "other")
ANSWERS = ("unknown", *(value for topic in TOPICS for value in NOTES[topic]["values"]))
# One acoustic unit per bounded answer, generated from learned Mimi codes at inference.
SPOKEN = {
    "unknown": "I don't know",
    "seven": "Seven",
    "eleven": "Eleven",
    "east": "East",
    "west": "West",
    "R-4017": "The code is R four zero one seven",
    "R-4107": "The code is R four one zero seven",
}
RESERVED = {
    "light": "What color does the guide recommend",
    "repeat": "Could you check that again",
    "hours": "When do they open up on Fridays",
    "badge": "Where should I go for my badge",
    "access": "Can I have the access code",
    "other": "This is blue",
}


def build(out, phrases=False):
    scripts = json.loads((ROOT / "data/curriculum.json").read_text())
    for split, voices in [("train", ("kal", "rms", "slt")), ("test", ("awb",))]:
        root = out / split
        root.mkdir(parents=True, exist_ok=True)
        rows = []
        for voice in voices:
            for target in INTENTS:
                for i, phrase in enumerate(
                    scripts[target] if split == "train" else [RESERVED[target]]
                ):
                    name = f"b3-{voice}-{target}-{i}"
                    wav = root / (name + ".wav")
                    write_wav(
                        wav, np.pad(speech(voice, phrase + "."), (RATE // 8, RATE // 2))
                    )
                    rows.append(
                        {
                            "session_id": name,
                            "wav": wav.name,
                            "input_speaker": "flite/" + voice,
                            "text": phrase,
                            "target": target,
                        }
                    )
        (root / "manifest.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )
    build_voice(out / "voice", phrases)


def build_voice(root, phrases):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    phrases_text = {
        "seven": "The office opens at seven",
        "eleven": "The office opens at eleven",
        "east": "Use the east entrance",
        "west": "Use the west entrance",
    }
    for label, text in SPOKEN.items():
        if phrases and label in phrases_text:
            text = phrases_text[label]
        name = (
            "b3-slt-phrase-" if phrases and label in phrases_text else "b3-slt-"
        ) + label
        wav = root / (name + ".wav")
        ticks = reference(text.replace("don't", "do not"), wav)
        rows.append(
            {
                "session_id": name,
                "wav": wav.name,
                "word": label,
                "text": text.replace("don't", "do not"),
                "spoken_ticks": int(ticks),
            }
        )
    (root / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--phrases", action="store_true")
    a = p.parse_args()
    build(a.out, a.phrases)
