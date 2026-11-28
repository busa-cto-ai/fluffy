"""Render aligned multi-clause training and calibration speech from the admitted timing scripts."""

import argparse
import json
import random
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.admission import file_hash

from .admission import verify_rows
from .corpus import ROOT, WORK, write_json
from .teacher import RATE, VOICE, aligned_voice, phone_ids
from .timing_data import ARTIFACT, INDEX
from .voice_text import DIGITS, phrases

FOLDER = "speech-meridiem-v2"
SPLITS = ("train-clauses", "calibration-clauses")


def texts(split):
    if split not in SPLITS:
        raise ValueError(f"Unknown clause split: {split}")
    source = "train" if split == "train-clauses" else "calibration"
    path = ARTIFACT / (source + ".jsonl")
    if file_hash(path) != json.loads(INDEX.read_text())["splits"][source]["sha256"]:
        raise ValueError("Timing texts differ from the admitted inventory")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if source == "calibration":
        return sorted(r["text"] for r in rows)
    groups = [r["text"] for r in rows if not r["comma"]]
    numerals = set(DIGITS) | {
        "ten",
        "eleven",
        "twelve",
        "fifteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
    }
    numeric = {text for text in groups if set(text.lower().split()) & numerals}
    rng = random.Random(6061)
    selected = set(
        rng.sample(sorted(set(groups) - numeric), 96) + rng.sample(sorted(numeric), 160)
    )
    return sorted(r["text"] for r in rows if r["text"].replace(",", "") in selected)


def render(workers, *, inventories=None):
    root = WORK / FOLDER
    lexicon = json.loads((root / "lexicon.json").read_text())
    admitted = json.loads(INDEX.read_text())
    if (
        file_hash(WORK / "teacher/aligned.onnx") != admitted["teacher_onnx_sha256"]
        or file_hash(WORK / "teacher/voices-v1.0.bin") != admitted["styles_sha256"]
    ):
        raise ValueError("Different single-voice reference teacher")
    session, teacher = aligned_voice(2)
    style = teacher.get_voice_style(VOICE)
    reserved = {text for s in ("development", "test") for text in phrases(s)}
    if inventories is None:
        inventories = {split: texts(split) for split in SPLITS}
    for split, inventory in inventories.items():
        if len(set(inventory)) != len(inventory) or set(inventory) & reserved:
            raise ValueError("Repeated or reserved clause script")
        reserved.update(inventory)
        dest = root / split
        dest.mkdir(parents=True, exist_ok=True)
        index = (
            ROOT.parents[2]
            / "datasets/receptionist-v1/meridiem-v2"
            / (split + ".jsonl")
        )
        admitted = (
            {
                r["text"]: r["sha256"]
                for r in map(json.loads, index.read_text().splitlines())
            }
            if index.exists()
            else {}
        )
        if admitted and set(admitted) != set(inventory):
            raise ValueError(f"Existing admission index has different texts: {split}")
        if admitted and (dest / "manifest.json").is_file():
            existing = json.loads((dest / "manifest.json").read_text())
            if [row["text"] for row in existing] == inventory:
                try:
                    verify_rows(split, "target_voice", existing, speech_folder=FOLDER)
                except (ValueError, FileNotFoundError):
                    pass
                else:
                    continue

        def generate(item, dest=dest, split=split, admitted=admitted):
            i, text = item
            phones = phone_ids(text, lexicon)
            wav = dest / f"{i:04}.wav"
            signal, duration = session.run(
                None,
                {
                    "tokens": np.array([phones], dtype=np.int64),
                    "style": style[len(phones) - 2],
                    "speed": np.array([1.0], dtype=np.float32),
                },
            )
            duration = duration.flatten()
            if len(phones) != len(duration) or signal.size != int(duration.sum()) * 600:
                raise ValueError(f"Invalid alignment for {text}")
            pcm = np.rint(np.clip(signal.flatten(), -1, 1) * 32767).astype("<i2")
            temp = wav.with_suffix(".partial")
            with wave.open(str(temp), "wb") as f:
                f.setparams((1, 2, RATE, 0, "NONE", "PCM"))
                f.writeframes(np.pad(pcm, (0, RATE // 2)).tobytes())
            digest = file_hash(temp)
            if admitted and digest != admitted[text]:
                raise ValueError(
                    f"Regeneration differs from the admitted recording for {text}"
                )
            temp.replace(wav)
            return {
                "text": text,
                "phones": phones,
                "durations": duration.tolist(),
                "language": "en",
                "voice": VOICE,
                "split": split,
                "wav": wav.name,
                "sha256": digest,
            }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(generate, enumerate(inventory)))
        lines = "".join(
            json.dumps(
                {
                    "language": "en",
                    "role": "target_voice",
                    "voice": "kokoro-v1.0/" + VOICE,
                    "split": split,
                    "text": r["text"],
                    "sha256": r["sha256"],
                    "wav": f"{FOLDER}/{split}/{r['wav']}",
                },
                sort_keys=True,
            )
            + "\n"
            for r in rows
        )
        if index.exists() and index.read_text() != lines:
            raise ValueError(f"Rendered waveforms differ from {index}")
        index.write_text(lines)
        write_json(dest / "manifest.json", rows)
        print(split, len(rows), file_hash(index), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    render(p.parse_args().workers)
