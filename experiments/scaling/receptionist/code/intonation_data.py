"""Prepare word-matched statement and confirmation-question audio for the same reference voice."""

import argparse
import json
import random

from src.admission import file_hash

from .clause_data import FOLDER, render
from .corpus import ROOT, WORK, inventory, write_json
from .prosody_pairs import prompts, terminal_movement
from .teacher import vocabulary
from .timing_data import scripts as timing_scripts
from .voice_text import DIGITS

PREFIXES = {
    "train-intonation": (
        "I heard",
        "You did say",
        "We can confirm",
        "You can repeat",
        "I did say",
        "We can check",
        "You can confirm",
        "I can repeat",
    ),
    "calibration-intonation": (
        "You heard",
        "I can confirm",
        "I did check",
        "We can repeat",
    ),
}
# Every complete utterance in both halves must differ from the existing acoustic curriculum.
WORDS = (
    "the room",
    "the room number",
    "the number for the appointment",
    "the appointment time",
    "the day for the appointment",
    "the time we meet",
    "the number you gave me",
    "the time you gave me",
    "the day you gave me",
    "the last number you heard",
    "the last time you heard",
    "the time for the front desk",
    "the appointment information",
    "the room you heard",
    "the day we meet",
    "the number I heard",
    "the time I heard",
    "the time for the appointment",
    "the day for the room",
    "the number you heard",
    "the room for the appointment",
    "the appointment",
    "the number",
    "the information",
    "the last part",
    "the room at the front desk",
    "the time",
    "the day",
)


def scripts():
    root = WORK / FOLDER
    groups = ("train", "train-rich", "train-clauses")
    texts = {
        row["text"]
        for split in groups
        for row in json.loads((root / split / "manifest.json").read_text())
    }
    questions = {t[:-1] for t in texts if t.endswith("?")}
    statements = {t[:-1] for t in texts if t.endswith(".")}
    reserved = (
        {t.rstrip("?.") for t in texts}
        | set(prompts("original"))
        | set(prompts("confirmations"))
    )
    reserved.update(r["text"].rstrip("?.") for r in timing_scripts())
    rooms = [
        "room " + " ".join(DIGITS[int(c)] for c in value)
        for value in inventory("train", "room")
    ]
    rng = random.Random(2811)
    result = {}
    for split, starts in PREFIXES.items():
        n = 128 if split == "train-intonation" else 32
        selected = []
        for endings in (rooms, WORDS):
            pool = sorted(
                {f"{start} {ending}" for start in starts for ending in endings}
                - reserved
            )
            selected += rng.sample(pool, n)
        reserved.update(selected)
        result[split] = sorted(s + p for s in selected for p in (".", "?"))
    lexicon = json.loads((root / "lexicon.json").read_text())
    missing = {
        w for lines in result.values() for line in lines for w in vocabulary(line)
    } - lexicon.keys()
    if missing:
        raise ValueError(
            f"Words outside the frozen pronunciation inventory: {sorted(missing)}"
        )
    return result, {
        "original_utterances": sum(
            len(json.loads((root / s / "manifest.json").read_text())) for s in groups
        ),
        "distinct_existing_questions": len(questions),
        "existing_word_matched_pairs": len(questions & statements),
    }


def audit(inventories, baseline):
    import wave

    import numpy as np

    summary = {}
    for split, scripts in inventories.items():
        root = WORK / FOLDER / split
        rows = json.loads((root / "manifest.json").read_text())
        assert [r["text"] for r in rows] == scripts
        pairs = {}
        for row in rows:
            with wave.open(str(root / row["wav"]), "rb") as stream:
                assert (
                    stream.getframerate(),
                    stream.getnchannels(),
                    stream.getsampwidth(),
                ) == (24000, 1, 2)
                pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
            assert (
                len(pcm) == 600 * sum(row["durations"]) + 12000
                and not pcm[-12000:].any()
            )
            values = pairs.setdefault(row["text"][:-1], {})
            values[row["text"][-1]] = terminal_movement(pcm)
        contrast = [v["?"] - v["."] for v in pairs.values() if None not in v.values()]
        summary[split] = {
            "recordings": len(rows),
            "word_matched_pairs": len(pairs),
            "measurable_pairs": len(contrast),
            "reference_contrast_at_least_one_semitone": sum(
                abs(x) >= 1 for x in contrast
            ),
            "positive_at_least_one_semitone": sum(x >= 1 for x in contrast),
            "negative_at_least_one_semitone": sum(x <= -1 for x in contrast),
            "manifest_sha256": file_hash(root / "manifest.json"),
        }
    write_json(
        ROOT / "results/intonation-data.json",
        {
            "language": "en",
            "reference": "kokoro-v1.0/af_heart",
            "existing_acoustic_training_inventory": baseline,
            "new_reference_audio": summary,
            "metric": "Question minus statement terminal pitch movement in the clean reference only. No candidate has trained on these audio pairs.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    inventories, base = scripts()
    render(args.workers, inventories=inventories)
    audit(inventories, base)
