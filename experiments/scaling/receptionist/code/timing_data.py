"""Extract single-voice duration targets for matched English clause-boundary examples."""

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.admission import file_hash

from .corpus import ROOT, WORK, inventory, write_json
from .teacher import VOICE, phone_ids
from .voice_text import phrases, reply

ARTIFACT = WORK / "timing-pairs-v1"
INDEX = ROOT.parents[2] / "datasets/receptionist-v1/timing-pairs-v1.json"
TRAIN_STARTS = (
    "If you have the time",
    "If that is convenient",
    "If you have the appointment",
    "To check the number",
    "For the room",
    "To confirm the day",
    "If you can meet",
    "At the front desk",
    "If you didn't catch the time",
    "For the last part",
    "If you heard the number",
    "If you mean the front desk",
)
TRAIN_ENDS = (
    "we can meet at the desk",
    "let me repeat the time",
    "please check the sign",
    "could you confirm the day",
    "you can take the elevator",
    "please say the number",
    "I'll repeat the last part",
    "we can check the room",
    "please come to the desk",
    "we can confirm the appointment",
    "please repeat the time",
)
CALIBRATION_STARTS = (
    "To check the time",
    "If you can come to the desk",
    "For the time you gave me",
    "If you have the number",
    "To confirm the last part",
    "If the day is convenient",
)
CALIBRATION_ENDS = (
    "please confirm which day",
    "let me check the number",
    "we can meet at the elevator",
    "could you repeat the day",
    "I'll check the room",
)


def scripts():
    # These auditory teaching scripts use the training lexicon. No service, day or
    # handbook associates any spoken number with an operational fact.
    train = {(a, b) for a in TRAIN_STARTS for b in TRAIN_ENDS}
    rng = random.Random(20291)
    for field, patterns in (
        (0, ("At {}", "If you mean {}", "To confirm {}", "For the appointment at {}")),
        (2, ("For room {}", "If you mean room {}", "At room {}", "To check room {}")),
    ):
        values = inventory("train", "opening" if field == 0 else "room")
        for value in rng.sample(values, min(64, len(values))):
            spoken = (
                reply(field, value)
                .removeprefix("We open at ")
                .removeprefix("Please use room ")
                .replace("a.m.", "ay em")
                .replace("p.m.", "pee em")
                .rstrip(".")
            )
            for pattern in patterns:
                for b in rng.sample(TRAIN_ENDS, 2):
                    train.add((pattern.format(spoken), b))
    calibration = {(a, b) for a in CALIBRATION_STARTS for b in CALIBRATION_ENDS}
    for split, pairs in (("train", train), ("calibration", calibration)):
        for a, b in sorted(pairs):
            for mark in ("", ","):
                yield {
                    "split": split,
                    "text": a + mark + " " + b + ".",
                    "comma": bool(mark),
                }


def build(workers):
    import onnx
    import onnxruntime as ort

    # Fetch the duration tensor directly from the same graph used to render audio.
    teacher = WORK / "teacher"
    graph = onnx.utils.Extractor(onnx.load(teacher / "aligned.onnx")).extract_model(
        ["tokens", "style", "speed"], ["/encoder/Cast_output_0"]
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        graph.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    with np.load(teacher / "voices-v1.0.bin") as voices:
        style = voices[VOICE]
    lexicon = json.loads((WORK / "speech/train-rich/lexicon.json").read_text())

    def targets(ids):
        (duration,) = session.run(
            ["/encoder/Cast_output_0"],
            {
                "tokens": np.array([ids], dtype=np.int64),
                "style": style[len(ids) - 2],
                "speed": np.array([1.0], dtype=np.float32),
            },
        )
        dur = duration.flatten().astype(int).tolist()
        if len(ids) != len(dur) or min(dur) < 1:
            raise ValueError("Invalid phone alignment")
        return dur

    # Compare the abbreviated graph execution to actual stored waveform alignments.
    for split in ("train", "train-rich"):
        old = json.loads((WORK / "speech" / split / "manifest.json").read_text())
        for row in old[:: max(1, len(old) // 4)]:
            if targets(row["phones"]) != row["durations"]:
                raise ValueError(
                    "Duration-only inference disagrees with the waveform teacher"
                )
    held_out = {text for split in ("development", "test") for text in phrases(split)}

    def align(row):
        if row["text"] in held_out:
            raise ValueError("Reserved factual script in timing supervision")
        ids = phone_ids(row["text"], lexicon)
        return {**row, "phones": ids, "durations": targets(ids)}

    ARTIFACT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(align, scripts()))
    if len(rows) != len({r["text"] for r in rows}):
        raise ValueError("Overlap in timing scripts")
    by_split = {}
    contents = {}
    for split in ("train", "calibration"):
        subset = [r for r in rows if r["split"] == split]
        contents[split] = "".join(
            json.dumps(r, sort_keys=True) + "\n" for r in subset
        ).encode()
        by_split[split] = {
            "rows": len(subset),
            "sha256": hashlib.sha256(contents[split]).hexdigest(),
        }
    meta = {
        "language": "en",
        "voice": VOICE,
        "source": "Synthetic English single-voice phoneme duration labels only",
        "teacher_onnx_sha256": file_hash(WORK / "teacher/aligned.onnx"),
        "styles_sha256": file_hash(WORK / "teacher/voices-v1.0.bin"),
        "lexicon_sha256": file_hash(WORK / "speech/train-rich/lexicon.json"),
        "splits": by_split,
    }
    if INDEX.exists() and json.loads(INDEX.read_text()) != meta:
        raise ValueError("Timings differ from the admitted corpus")
    for split, data in contents.items():
        path = ARTIFACT / (split + ".jsonl")
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    tmp = INDEX.with_suffix(".tmp")
    write_json(tmp, meta)
    tmp.replace(INDEX)
    print(by_split, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    build(p.parse_args().workers)
