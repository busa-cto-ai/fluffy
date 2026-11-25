"""Prepare two outcome-independent blind clips and a different-text voice reference."""

import argparse
import json
import random
import shutil
from pathlib import Path

from src.admission import file_hash

from .prepare import PANEL, reference


def export(scored, out, panel_path=PANEL):
    result = json.loads((scored / "score.json").read_text())
    if result["split"] != "test" or result["panel_sha256"] != file_hash(panel_path):
        raise ValueError("Expected the reserved test panel")
    cases = result["cases"]
    out.mkdir(parents=True, exist_ok=False)
    for name, i in zip(
        ("A", "B"), random.Random(43).sample(range(len(cases)), 2), strict=True
    ):
        source = scored / f"sample-{i:02}.wav"
        if file_hash(source) != cases[i]["sample"]["sha256"]:
            raise ValueError("Listening file differs from scored output")
        shutil.copyfile(source, out / f"{name}.wav")
    reference(json.loads(panel_path.read_text())["reference"], out / "reference.wav")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scored", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--panel", type=Path, default=PANEL)
    a = parser.parse_args()
    export(a.scored, a.out, a.panel)
