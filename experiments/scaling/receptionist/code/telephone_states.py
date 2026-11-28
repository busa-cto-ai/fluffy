"""Cache endpoint states for conversational requests and independent English audiobook speech."""

import argparse
import fcntl
import json
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace

from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import MimiCodec

from .admission import verify_rows
from .corpus import ROOT, WORK
from .hours_fit import capture, telephone
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .telephone_data import INDEX, SOURCE, SPLITS, normalize, scripts
from .voice import CODEC, read_pcm
from .weekday_fit import parent_listener
from .weekday_states import load

LEXICAL = INDEX / "librispeech-hours.json"


def book_rows(device):
    spec = read(LEXICAL)
    catalog = INDEX.parent / "librispeech/train.jsonl"
    if file_hash(catalog) != spec["source_sha256"]:
        raise ValueError("Wrong LibriSpeech split")
    picked = {x["id"]: x for x in spec["rows"]}
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    found = set()
    for line in catalog.open():
        row = json.loads(line)
        key = row["session_id"]
        if key not in picked:
            continue
        found.add(key)
        choice = picked[key]
        path = catalog.parent / row["wav"]
        if (
            file_hash(path) != choice["wav_sha256"]
            or row["pcm16_sha256"] != choice["pcm16_sha256"]
            or row["group"] != choice["speaker"]
        ):
            raise ValueError("Changed lexical recording")
        heard = asr(path)
        actual = normalize(heard).split()
        expected = normalize(row["transcript"]).split()
        word = choice["word"].lower()
        if word not in expected:
            raise ValueError("Wrong lexical label")
        agreed = (
            word in actual
            and SequenceMatcher(None, expected, actual, autojunk=False).ratio() >= 0.72
        )
        yield (
            {
                **choice,
                "field": int(word == "hours"),
                "text": row["transcript"],
                "heard": heard,
                "language": "en",
                "split": "train-lexical",
                "admitted": agreed,
            },
            path,
        )
    if found != set(picked):
        raise ValueError("Missing lexical source")


def extract(run, part, device):
    index = LEXICAL if part == "lexical" else INDEX / (SPLITS[part] + ".jsonl")
    dest = run / (part + "-states.pt")
    inputs = {
        "index": file_hash(index),
        "listener": file_hash(BASE / "listener.pt"),
        "codec": file_hash(CODEC),
        "module": file_hash(Path(__file__)),
        "capture": file_hash(ROOT / "code/hours_fit.py"),
        "source": file_hash(SOURCE)
        if part != "lexical"
        else file_hash(WORK.parent / "whisper-small.en/model.safetensors"),
    }
    if dest.exists():
        if load(dest)["inputs"] != inputs:
            raise ValueError("State cache changed")
        return
    engine = SimpleNamespace(
        device=device,
        listener=parent_listener().to(device),
        input=MimiCodec(device, weights=CODEC),
    )
    if part == "lexical":
        pairs = book_rows(device)
    else:
        root = WORK / "callers" / SPLITS[part]
        records = read(root / "manifest.json")
        verify_rows(SPLITS[part], "input", records)
        if [
            {k: r[k] for k in q} for r, q in zip(records, scripts(part), strict=True)
        ] != list(scripts(part)):
            raise ValueError("Recorded script mismatch")
        pairs = ((r, root / r["wav"]) for r in records)
    ds = {"inputs": inputs, "rows": [], "states": [], "excluded": []}
    for row, path in pairs:
        if not row.get("admitted", True):
            ds["excluded"].append(
                {"id": row["id"], "reason": "ASR disagreement", "heard": row["heard"]}
            )
            continue
        pcm = read_pcm(path)
        for channel, signal in (("wideband", pcm), ("telephone", telephone(pcm))):
            turns = capture(engine, signal, 2)
            # Keep all outcomes in development denominators, including missing or multiple endpoints.
            if len(turns) != 1:
                ds["excluded"].append(
                    {
                        "id": row["id"],
                        "field": row["field"],
                        "channel": channel,
                        "reason": "endpoints",
                        "count": len(turns),
                    }
                )
                continue
            ds["rows"].append({**row, "channel": channel})
            ds["states"].append(turns[0])
    atomic_save(ds, dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("part", choices=("fit", "development", "lexical"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / (a.part + "-states.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        extract(a.run, a.part, a.device)
