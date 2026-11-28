"""Pair held-out branch-hour questions with English social turns in the same caller channel."""

import json

from src.admission import file_hash

from .harper_hours import BASE as WORK
from .harper_hours import INDEX
from .harper_hours import prepare as crop

SAFE = {
    "oh",
    "okay",
    "ok",
    "alright",
    "all",
    "right",
    "yeah",
    "yes",
    "no",
    "nope",
    "hi",
    "hello",
    "good",
    "morning",
    "afternoon",
    "bye",
    "goodbye",
    "thanks",
    "thank",
    "you",
    "very",
    "much",
    "so",
    "great",
    "well",
    "fine",
    "today",
    "have",
    "a",
    "nice",
    "day",
    "that's",
    "it",
    "everything",
    "for",
    "now",
    "problem",
    "um",
    "uh",
    "and",
    "too",
    "welcome",
    "sure",
    "perfect",
    "evening",
    "sounds",
    "wonderful",
    "fantastic",
}


def prepare():
    rows = []
    sources = json.loads(INDEX.read_text())
    index = INDEX.with_name("harper-social.json")
    if index.exists():
        originals = {r["id"]: r for r in sources["rows"]}
        for row in json.loads(index.read_text())["rows"]:
            original = originals[row["id"]]
            a, b = row["crop_ms"]
            left, right = original["crop_ms"]
            if (
                row["speaker"] != original["speaker"]
                or row["source_sha256"] != original["source_sha256"]
                or not (b <= left or a >= right)
                or set(row["text"].split()) - SAFE
            ):
                raise ValueError("Control crop, source, or wording mismatch")
            crop({**row, "blob": original["blob"]}, directory="social")
        return
    for original in sources["rows"]:
        key = original["id"]
        path = WORK / "harper/data/transcript" / (key + ".json")
        raw = WORK / "source" / (key + ".wav")
        if (
            file_hash(path) != original["transcript_sha256"]
            or file_hash(raw) != original["source_sha256"]
        ):
            raise ValueError("Source conversation differs")
        turns = [
            t for t in json.loads(path.read_text()) if t["speaker_role"] == "caller"
        ]
        options = []
        for i, t in enumerate(turns):
            words = t["human_transcript"].split()
            if (
                len(words) < 2
                or set(words) - SAFE
                or t["duration_ms"] < 650
                or t["index"] == original["segment_index"]
            ):
                continue
            a = t["start_ms"]
            b = a + t["duration_ms"]
            lo = max(
                a - 200,
                0,
                turns[i - 1]["start_ms"] + turns[i - 1]["duration_ms"] if i else 0,
            )
            hi = min(
                b + 200, turns[i + 1]["start_ms"] if i + 1 < len(turns) else b + 200
            )
            if (
                a >= lo
                and b <= hi
                and (hi <= original["crop_ms"][0] or lo >= original["crop_ms"][1])
            ):
                options.append((len(words), t, lo, hi))
        if not options:
            continue
        _, t, lo, hi = max(options, key=lambda e: e[0])
        result = crop(
            {
                "id": key,
                "crop_ms": [lo, hi],
                "blob": original["blob"],
                "source_sha256": original["source_sha256"],
            },
            directory="social",
        )
        rows.append(
            {
                "id": key,
                "speaker": original["speaker"],
                "text": t["human_transcript"],
                "language": "en",
                "split": "development",
                "segment": t["index"],
                "crop_ms": [lo, hi],
                "source_sha256": original["source_sha256"],
                "wav_sha256": result["wav_sha256"],
            }
        )
    spec = {
        k: sources[k]
        for k in ("source", "attribution", "revision", "license", "license_url")
    }
    spec.update(
        use="Held-out gate false-positive control. One greeting, short acknowledgment or closing per existing evaluation caller with an eligible turn.",
        rows=rows,
    )
    index.write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
