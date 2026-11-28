"""Build a separate single-voice corpus with the American-English letter A in a.m."""

import argparse
import json
import multiprocessing
import os
import shutil
import wave
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.admission import file_hash

from .admission import verify_rows
from .corpus import ROOT, WORK, write_json
from .teacher import RATE, VOICE, aligned_voice, phone_ids

FOLDER = "speech-meridiem-v2"
SPLITS = ("train", "train-rich", "development")
INDEX = ROOT.parents[2] / "datasets/receptionist-v1/meridiem-v2"


def initialize():
    global session, style, corrected, original
    session, engine = aligned_voice()
    style = engine.get_voice_style(VOICE)
    original = json.loads((WORK / "speech/train-rich/lexicon.json").read_text())

    def pronounce(text):
        return list(
            engine.tokenizer.tokenize(engine.tokenizer.phonemize(text, "en-us"))
        )

    corrected = {**original, "ay": pronounce("A")}
    if original["ay"] != pronounce("I") or corrected["ay"] == original["ay"]:
        raise ValueError(
            "The pinned tokenizer and source lexicon do not match this correction"
        )


def build_row(task):
    split, row = task
    path = WORK / FOLDER / split / row["wav"]
    source = WORK / "speech" / split / row["wav"]
    if row["phones"] != phone_ids(row["text"], original):
        raise ValueError(f"Original alignment mismatch at {source}")
    ids = phone_ids(row["text"], corrected)
    revised = ids != row["phones"]
    if not revised:
        shutil.copyfile(source, path)
        return row, False
    signal, durations = session.run(
        None,
        {
            "tokens": np.array([ids], dtype=np.int64),
            "style": style[len(ids) - 2],
            "speed": np.array([1.0], dtype=np.float32),
        },
    )
    durations = durations.flatten()
    if len(ids) != len(durations) or signal.size != int(durations.sum()) * 600:
        raise ValueError(f"Invalid alignment for {row['text']}")
    pcm = np.rint(np.clip(signal.flatten(), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        f.writeframes(np.pad(pcm, (0, RATE // 2)).tobytes())
    return {
        **row,
        "phones": ids,
        "durations": durations.tolist(),
        "sha256": file_hash(path),
    }, True


def build(workers, *, test_only=False):
    root = WORK / FOLDER
    root.mkdir(parents=True, exist_ok=True)
    INDEX.mkdir(parents=True, exist_ok=True)
    initialize()
    lexicon = root / "lexicon.json"
    if lexicon.exists():
        if json.loads(lexicon.read_text()) != corrected:
            raise ValueError("Corrected lexicon differs from the existing corpus")
    elif test_only:
        raise ValueError("Prepare the training pronunciation lexicon first")
    else:
        write_json(lexicon, corrected)
    result = {}
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=initialize,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for split in (("test",) if test_only else SPLITS):
            dest = root / split
            dest.mkdir(exist_ok=True)
            source = WORK / "speech" / split / "manifest.json"
            originals = json.loads(source.read_text())
            verify_rows(split, "target_voice", originals)
            rows = []
            changed = 0
            for row, modified in pool.map(
                build_row, ((split, r) for r in originals), chunksize=4
            ):
                rows.append(row)
                changed += modified
            lines = [
                {
                    "text": r["text"],
                    "wav": f"{FOLDER}/{split}/{r['wav']}",
                    "role": "target_voice",
                    "split": split,
                    "language": "en",
                    "voice": "kokoro-v1.0/" + VOICE,
                    "sha256": r["sha256"],
                }
                for r in rows
            ]
            data = "".join(json.dumps(line, sort_keys=True) + "\n" for line in lines)
            index = INDEX / (split + ".jsonl")
            if index.exists() and index.read_text() != data:
                raise ValueError("Corrected samples differ from the admitted index")
            tmp = index.with_suffix(".tmp")
            tmp.write_text(data)
            os.replace(tmp, index)
            write_json(dest / "manifest.json", rows)
            result[split] = {
                "recordings": len(rows),
                "regenerated": changed,
                "copied": len(rows) - changed,
                "original_manifest": file_hash(source),
                "index_sha256": file_hash(index),
            }
    write_json(
        INDEX / ("test-provenance.json" if test_only else "provenance.json"),
        {
            "based_on": "receptionist-v1",
            "voice": VOICE,
            "patch": "English a.m. uses the tokenization of the letter A instead of the spelling ay",
            "old_ay": original["ay"],
            "new_ay": corrected["ay"],
            "splits": result,
        },
    )
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--test-only", action="store_true", help="Prepare final reference recordings using the frozen training pronunciation lexicon.")
    args = p.parse_args()
    build(args.workers, test_only=args.test_only)
