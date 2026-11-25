"""Build deterministic English listener inputs. Keep all assistant audio model-generated."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.phase_b.b1_speech.code.build import speech, write_wav
from src.codec import RATE

EXPERIMENT = Path(__file__).resolve().parents[1]
CURRICULUM = EXPERIMENT / "data/curriculum.json"


def build(out, expanded=False):
    spec = json.loads(CURRICULUM.read_text())
    for split in ("train", "test"):
        subset = spec[split]
        root = out / split
        root.mkdir(parents=True, exist_ok=True)
        rows = []
        for voice in subset["voices"]:
            items = [
                (form.format(color), color)
                for form in subset["color"]
                for color in spec["colors"]
            ]
            items.extend((form, "other") for form in subset["other"])
            if expanded:
                extra = json.loads((EXPERIMENT / "data/expanded.json").read_text())[
                    split
                ]
                items.extend(
                    (form.format(color), color)
                    for form in extra["color"]
                    for color in spec["colors"]
                )
                items.extend((form, "other") for form in extra["other"])
            for index, (text, target) in enumerate(items):
                name = f"b2-{split}-{voice}-{index:02}"
                path = root / (name + ".wav")
                write_wav(
                    path, np.pad(speech(voice, text + "."), (RATE // 8, RATE // 2))
                )
                rows.append(
                    {
                        "session_id": name,
                        "wav": path.name,
                        "input_speaker": "flite/" + voice,
                        "language": "en",
                        "text": text,
                        "target": target,
                    }
                )
        (root / "manifest.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    build(args.out, args.expanded)
