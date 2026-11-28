"""Render and index the training-only prosody curriculum using the pinned local teacher."""

import argparse
import json
import wave
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from src.admission import file_hash

from .corpus import ROOT, WORK, write_json
from .teacher import RATE, VOICE, vocabulary
from .voice_curriculum import rich_items

SPLIT = "train-rich"
DEST = WORK / "speech" / SPLIT


def initialize():
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    global session, tokenizer, style, lexicon
    root = WORK / "teacher"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(root / "aligned.onnx"),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )
    model = Kokoro.from_session(session, str(root / "voices-v1.0.bin"))
    tokenizer = model.tokenizer
    style = model.get_voice_style(VOICE)
    lexicon = json.loads((WORK / "speech/lexicon.json").read_text())


def render(task):
    index, (text, value) = task
    words = vocabulary(text)
    for word in words:
        if word not in lexicon:
            pronunciation = (
                word if word in ".,?!" else tokenizer.phonemize(word, "en-us")
            )
            lexicon[word] = list(tokenizer.tokenize(pronunciation))
    ids = []
    for i, word in enumerate(words):
        if i and word not in ".,?!":
            ids.append(16)
        ids.extend(lexicon[word])
    phones = [0, *ids, 0]
    path = DEST / f"{index:04}.wav"
    cache = path.with_suffix(".json")
    if cache.exists() and path.exists():
        row = json.loads(cache.read_text())
        if (
            row["phones"] == phones
            and row["text"] == text
            and row["sha256"] == file_hash(path)
        ):
            return row, {w: lexicon[w] for w in words}
    signal, duration = session.run(
        None,
        {
            "tokens": np.array([phones], dtype=np.int64),
            "style": style[len(ids)],
            "speed": np.array([1.0], dtype=np.float32),
        },
    )
    duration = duration.flatten()
    if len(phones) != len(duration) or signal.size != int(duration.sum()) * 600:
        raise ValueError(f"Aligned teacher returned inconsistent timing for {text!r}")
    pcm = np.rint(np.clip(signal.flatten(), -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", "PCM"))
        f.writeframes(np.pad(pcm, (0, RATE // 2)).tobytes())
    row = {
        "text": text,
        "phones": phones,
        "durations": duration.tolist(),
        "value": value,
        "voice": VOICE,
        "language": "en",
        "split": SPLIT,
        "wav": path.name,
        "sha256": file_hash(path),
    }
    write_json(cache, row)
    return row, {w: lexicon[w] for w in words}


def build(workers):
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    spellings = json.loads((WORK / "speech/lexicon.json").read_text())
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for row, lex in pool.map(render, enumerate(rich_items()), chunksize=4):
            rows.append(row)
            spellings.update(lex)
            if len(rows) % 250 == 0:
                print(f"{len(rows)} references ready", flush=True)
    write_json(DEST / "manifest.json", rows)
    write_json(DEST / "lexicon.json", spellings)
    manifest = ROOT.parents[2] / "datasets/receptionist-v1/train-rich.jsonl"

    def record(r):
        return {
            "language": "en",
            "role": "target_voice",
            "sha256": r["sha256"],
            "split": SPLIT,
            "text": r["text"],
            "voice": "kokoro-v1.0/" + VOICE,
            "wav": f"speech/{SPLIT}/{r['wav']}",
        }

    data = "".join(json.dumps(record(r), sort_keys=True) + "\n" for r in rows)
    if manifest.exists() and manifest.read_text() != data:
        raise ValueError(
            "Rendered waveforms differ from the versioned train-rich manifest"
        )
    manifest.write_text(data)
    print(f"{len(rows)} training recordings, {file_hash(manifest)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    build(parser.parse_args().workers)
