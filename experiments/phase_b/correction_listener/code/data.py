"""Fixed voices and wordings for split-disjoint listener training and evaluation."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "neural_speech/results/fit-01/policy.pt"
SPEC = json.loads((ROOT / "data/split.json").read_text())


DIALOGUE = json.loads((ROOT / "data/dialogue.json").read_text())


def clips(split, dialogue=False):
    spec = DIALOGUE if dialogue else SPEC
    folder = ROOT / "data/dialogue" if dialogue else ROOT / "data"
    for voice in spec[split + "_voices"]:
        for group, templates in spec[split].items():
            for j, template in enumerate(templates):
                for name in ("alpha", "bravo") if "{}" in template else ("",):
                    text = template.format(name)
                    key = f"{group}-{j}" + (f"-{name}" if name else "")
                    yield (
                        group,
                        name,
                        voice,
                        text,
                        folder / split / voice / f"{key}.wav",
                    )


if __name__ == "__main__":
    import argparse

    from openai import OpenAI

    from experiments.phase_b.owned_duplex.code.make_voices import render

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dialogue", action="store_true")
    args = p.parse_args()
    client = OpenAI(timeout=45, max_retries=2)
    for split in ("train", "test"):
        for _, _, voice, text, path in clips(split, args.dialogue):
            render(client, path, voice, text)
