"""Transcribe free-running phrase WAVs and independently synthesized SLT controls."""

import argparse
import json
import random
from pathlib import Path

from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber, normalize
from src.admission import file_hash
from src.codec import MimiCodec
from src.synthesis import load, save_audio

from .prepare import PANEL, reference


def spoken_words(text):
    numbers = {"1": "one", "2": "two", "3": "three", "5": "five", "7": "seven"}
    return [numbers.get(word, word) for word in normalize(text).split()]


def edits(expected, heard):
    previous = list(range(len(heard) + 1))
    for i, word in enumerate(expected, 1):
        current = [i]
        for j, other in enumerate(heard, 1):
            current.append(
                min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (word != other))
            )
        previous = current
    return previous[-1]


def score(checkpoint, weights, out, device, split, panel_path=PANEL):
    panel = json.loads(panel_path.read_text())
    training = {normalize(t) for t in panel.get("train", panel["train_words"])}
    development = {normalize(t) for t in panel["development"]}
    test = {normalize(t) for t in panel["test"]}
    if training & (development | test) or development & test:
        raise ValueError("Phrase splits overlap")
    prompts = (
        random.Random(43).sample(panel["train"], 16)
        if split == "training-probe"
        else panel[split]
    )
    out.mkdir(parents=True, exist_ok=False)
    model = load(checkpoint, device)
    codec = MimiCodec(device)
    for i, text in enumerate(prompts):
        save_audio(model, codec, text, out / f"sample-{i:02}.wav")
        reference(text, out / f"control-{i:02}.wav")
    del model, codec
    transcribe = load_transcriber(weights, device)
    cases = []
    for i, text in enumerate(prompts):
        case = {"text": text}
        for name in ("sample", "control"):
            path = out / f"{name}-{i:02}.wav"
            heard = transcribe(path)
            expected = normalize(text).split()
            case[name] = {
                "transcript": heard,
                "sha256": file_hash(path),
                "errors": edits(expected, spoken_words(heard)),
                "orthographic_errors": edits(expected, normalize(heard).split()),
            }
        cases.append(case)
    count = sum(len(normalize(t).split()) for t in prompts)
    results = {
        name: {
            "exact_phrases": sum(c[name]["errors"] == 0 for c in cases),
            "word_errors": sum(c[name]["errors"] for c in cases),
            "reference_words": count,
        }
        for name in ("sample", "control")
    }
    report = {
        "split": split,
        "panel_sha256": file_hash(panel_path),
        "checkpoint_sha256": file_hash(checkpoint),
        "metrics": results,
        "cases": cases,
    }
    (out / "score.json").write_text(json.dumps(report, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--split", choices=["training-probe", "development", "test"], required=True
    )
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--whisper", type=Path, default=Path("work/whisper-small.en"))
    a = parser.parse_args()
    score(a.checkpoint, a.whisper, a.out, a.device, a.split, a.panel)
