"""Balanced synthetic caller voices for out-of-scope utterances and independent telephone closures."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from datasets.review.harper_controls import SAFE
from datasets.review.harper_hours import BASE, COMMIT, prepare
from datasets.review.harper_hours import INDEX as HARPER
from src.admission import file_hash

from .corpus import ROOT
from .listener_review import read
from .telephone_data import INDEX, VOICES, normalize
from .telephone_eval import FRESH, SOCIAL
from .weekday_speakers import render_inventory

SPLIT = "train-dispatch-controls"
SPOKEN = INDEX / "harper-dispatch-controls.json"


def synthetic():
    scripts = read(ROOT / "data/dispatch-controls.json")["groups"]
    held = {
        normalize(r["text"])
        for r in read(INDEX / "dstc11-fields.json")["rows"] + read(SOCIAL)["rows"]
    }
    rows = []
    for g, group in enumerate(scripts):
        for j, text in enumerate(group):
            if normalize(text) in held:
                raise ValueError("Evaluation text entered fit")
            voices = VOICES["fit"]
            for v in (voices[(g + j) % 6], voices[(g + j + 3) % 6]):
                rows.append(
                    {
                        "id": f"dispatch-{g}-{j}-{v}",
                        "speaker": v,
                        "field": 0,
                        "text": text,
                        "language": "en",
                        "split": SPLIT,
                        "prompt": f"{g}-{j}",
                    }
                )
    render_inventory(rows, SPLIT)


def native():
    original = read(HARPER)
    held = {r["speaker"] for p in (HARPER, FRESH) for r in read(p)["rows"]}
    held_text = {normalize(r["text"]) for r in read(SOCIAL)["rows"]}
    if SPOKEN.exists():
        rows = read(SPOKEN)["rows"]
    else:
        repo = BASE / "harper"
        if (
            subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True
            ).strip()
            != COMMIT
        ):
            raise ValueError("Wrong HarperValleyBank release")
        rows = []
        per = {}
        seen = set()
        for meta in sorted((repo / "data/metadata").glob("*.json")):
            speaker = read(meta)["caller"]["speaker_id"]
            if speaker in held or per.get(speaker, 0) >= 5:
                continue
            src = repo / "data/transcript" / meta.name
            turns = [r for r in read(src) if r["speaker_role"] == "caller"]
            for j, t in enumerate(turns):
                text = t["human_transcript"]
                if (
                    len(text.split()) < 2
                    or set(text.split()) - SAFE
                    or t["duration_ms"] < 650
                    or normalize(text) in held_text
                    or (speaker, text) in seen
                ):
                    continue
                a = t["start_ms"]
                b = a + t["duration_ms"]
                lo = max(
                    0,
                    a - 200,
                    turns[j - 1]["start_ms"] + turns[j - 1]["duration_ms"] if j else 0,
                )
                hi = min(
                    b + 200, turns[j + 1]["start_ms"] if j + 1 < len(turns) else b + 200
                )
                if a < lo or b > hi:
                    continue
                sid = meta.stem
                blob = subprocess.check_output(
                    [
                        "git",
                        "-C",
                        repo,
                        "rev-parse",
                        f"HEAD:data/audio/caller/{sid}.wav",
                    ],
                    text=True,
                ).strip()
                rows.append(
                    {
                        "id": sid,
                        "speaker": speaker,
                        "text": text,
                        "language": "en",
                        "split": "train-dispatch",
                        "field": 0,
                        "segment_index": t["index"],
                        "crop_ms": [lo, hi],
                        "blob": blob,
                        "transcript_sha256": file_hash(src),
                        "metadata_sha256": file_hash(meta),
                    }
                )
                seen.add((speaker, text))
                per[speaker] = per.get(speaker, 0) + 1
                break
    if any(r["speaker"] in held or normalize(r["text"]) in held_text for r in rows):
        raise ValueError("Held-out speaker or social turn text in training")
    with ThreadPoolExecutor(max_workers=3) as pool:
        verified = list(pool.map(lambda r: prepare(r, directory="dispatch"), rows))
    spec = {
        k: original[k]
        for k in (
            "source",
            "attribution",
            "revision",
            "license",
            "license_url",
            "transform",
        )
    }
    spec.update(
        use="English caller social turns for learning to withhold schedule retrieval. All speakers are outside the two telephone development cohorts.",
        rows=verified,
    )
    if SPOKEN.exists() and spec != read(SPOKEN):
        raise ValueError("Changed training telephone inventory")
    if not SPOKEN.exists():
        SPOKEN.write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=("synthetic", "native"))
    (synthetic if p.parse_args().part == "synthetic" else native)()
