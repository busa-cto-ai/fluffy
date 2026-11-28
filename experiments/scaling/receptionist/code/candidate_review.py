"""Prepare a level-matched blind review of a frozen voice and its codec control."""

import argparse
import json
import random
from pathlib import Path

from src.admission import file_hash

from .corpus import write_json
from .voice_comparison import write_at_matched_level


def prepare(root, references, seed, extra_clause=False):
    facts = root / "dev-facts"
    pauses = root / "pauses"
    factual = json.loads((facts / "report.json").read_text())
    timing = json.loads((pauses / "report.json").read_text())
    manifest = references / "manifest.json"
    voice = file_hash(root / "voice.pt")
    if (
        factual["split"] != "development"
        or timing["split"] != "development"
        or factual["voice_sha256"] != voice
        or timing["voice_sha256"]["candidate"] != voice
        or factual["codec_sha256"] != timing["codec_sha256"]
        or file_hash(manifest) != timing["reference_manifest"]
    ):
        raise ValueError("Development inputs or renderer do not match")
    line = next(
        r for r in factual["phrases"] if r["text"] == "We open at nine ten a.m."
    )
    clauses = {
        r["pair"]: r
        for r in json.loads(manifest.read_text())
        if r["condition"] == "comma"
    }
    out = root / "blind-review"
    out.mkdir(exist_ok=False)
    a, b = line["conditions"]["generated"], line["conditions"]["codec"]
    for r in (a, b):
        if file_hash(facts / r["wav"]) != r["sha256"]:
            raise ValueError("Factual waveform mismatch")
    pairs = [(line["text"], facts / a["wav"], facts / b["wav"])]
    for index in ("0-1", "2-0") if extra_clause else ("0-1",):
        phrase = clauses[index]
        pairs.append(
            (
                phrase["text"],
                pauses / ("candidate-" + phrase["wav"]),
                pauses / ("codec-" + phrase["wav"]),
            )
        )
    rng = random.Random(seed)
    clips = []
    for i, (text, candidate, codec) in enumerate(pairs, 1):
        sources = [("generated", candidate), ("codec", codec)]
        rng.shuffle(sources)
        for letter, (mode, source) in zip("AB", sources, strict=True):
            dst = out / f"{i}{letter}.wav"
            gain = write_at_matched_level(source, dst)
            clips.append(
                {
                    "clip": dst.name,
                    "condition": mode,
                    "text": text,
                    "gain": gain,
                    "source_sha256": file_hash(source),
                    "sha256": file_hash(dst),
                }
            )
    write_json(
        root / "blind-review-key.json",
        {
            "voice_sha256": voice,
            "codec_sha256": factual["codec_sha256"],
            "seed": seed,
            "clips": clips,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("pause_references", type=Path)
    p.add_argument("--seed", type=int, default=42137)
    p.add_argument(
        "--extra-clause",
        action="store_true",
        help="Include a second longer sentence from a different prefix and ending",
    )
    a = p.parse_args()
    prepare(a.candidate, a.pause_references, a.seed, a.extra_clause)
