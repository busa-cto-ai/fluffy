"""Paired external reader panel with a shared evidence-release tick and six-second answer window."""

import hashlib
import wave

import numpy as np

from .common import FACTS, ROOT, WORK, jsonl, passages, questions

FRAME = 1920
TAIL = 75


def load_pcm(path):
    with wave.open(str(path)) as f:
        if f.getparams()[:3] != (1, 2, 24000):
            raise ValueError("Expected mono PCM16 at 24 kHz")
        x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    return np.pad(x, (0, (-len(x)) % FRAME)).reshape(-1, FRAME)


def panel():
    docs = list(passages("test"))
    for i, q in enumerate(questions("test")):
        path = WORK / "test" / ("matched-hours-" + q["id"] + ".wav")
        pcm = load_pcm(path)
        active = np.flatnonzero(np.sqrt(np.mean((pcm / 32768.0) ** 2, axis=1)) >= 0.006)
        for swap in (0, 1):
            doc = next(
                d
                for d in docs
                if d["kind"] == "competing"
                and d["family"] == q["family"]
                and d["swap"] == swap
                and d["reverse"] == ((i // 2) % 2)
            )
            yield {
                "id": q["id"] + "-swap" + str(swap),
                "q": q["id"],
                "wav": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "question": q["text"],
                "passage": doc["text"],
                "expected": FACTS[doc["labels"][q["role"]]],
                "swap": swap,
                "first_voiced": int(active[0]),
                "release": int(active[-1]) + 4,
                "answer_ticks": TAIL,
            }


if __name__ == "__main__":
    jsonl(ROOT / "data/comparison-panel.jsonl", panel())
