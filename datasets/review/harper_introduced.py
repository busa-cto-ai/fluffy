"""Prepare eleven English hours requests with self-introductions from six additional callers."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

from .harper_hours import BASE, COMMIT, INDEX, prepare, sha

OUTPUT = INDEX.with_name("harper-introduced.json")
# Reviewed in the pinned caller transcripts. Each turn requests only the branch hours.
TURNS = {
    "01f7ec3700424bc0": 2,
    "10de650dd51e4799": 2,
    "2a4cd03815db469a": 2,
    "33e00f807c604457": 7,
    "50273d1bd0fc4983": 3,
    "881602ec7ac94b3a": 3,
    "9aaffb9ac967432e": 4,
    "a9ee422cc94d445f": 3,
    "b0ced65122b441a8": 5,
    "c8bb710ae62d4566": 4,
    "db570fe7fb5343d3": 3,
}


def rows():
    repo = BASE / "harper"
    if (
        subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"], text=True
        ).strip()
        != COMMIT
    ):
        raise ValueError("Wrong source revision")
    reserved = json.loads(INDEX.read_text())["rows"]
    seen = {r["speaker"] for r in reserved}
    speakers = set()
    for key, i in TURNS.items():
        meta = repo / "data/metadata" / (key + ".json")
        trans = repo / "data/transcript" / (key + ".json")
        source = json.loads(meta.read_text())
        speaker = source["caller"]["speaker_id"]
        if speaker in seen or key in {r["id"] for r in reserved}:
            raise ValueError("Existing caller in fresh panel")
        turns = [
            t for t in json.loads(trans.read_text()) if t["speaker_role"] == "caller"
        ]
        j = next(j for j, t in enumerate(turns) if t["index"] == i)
        t = turns[j]
        a = t["start_ms"]
        b = a + t["duration_ms"]
        if "local branch hours" not in t["human_transcript"]:
            raise ValueError("Nonmatching target")
        lo = max(
            0,
            a - 200,
            turns[j - 1]["start_ms"] + turns[j - 1]["duration_ms"] if j else 0,
        )
        hi = min(b + 200, turns[j + 1]["start_ms"] if j + 1 < len(turns) else b + 200)
        if lo > a or hi < b:
            raise ValueError("Clipped request")
        yield {
            "id": key,
            "speaker": speaker,
            "primary": speaker not in speakers,
            "segment_index": i,
            "language": "en",
            "start_ms": a,
            "duration_ms": t["duration_ms"],
            "crop_ms": [lo, hi],
            "transcript_sha256": sha(trans.read_bytes()),
            "metadata_sha256": sha(meta.read_bytes()),
            "blob": subprocess.check_output(
                ["git", "-C", repo, "rev-parse", f"HEAD:data/audio/caller/{key}.wav"],
                text=True,
            ).strip(),
        }
        speakers.add(speaker)


if __name__ == "__main__":
    prior = json.loads(INDEX.read_text())
    spec = {
        k: prior[k]
        for k in (
            "attribution",
            "source",
            "license",
            "license_url",
            "revision",
            "transform",
        )
    }
    spec.update(
        split="development",
        use="Introduced requests for both branch hours. One primary recording per speaker. All six speakers are outside the earlier 36-caller panel.",
    )
    existing = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else None
    with ThreadPoolExecutor(max_workers=3) as pool:
        spec["rows"] = list(pool.map(prepare, existing["rows"] if existing else rows()))
    if existing and existing != spec:
        raise ValueError("Changed introduced-call panel")
    if not existing:
        OUTPUT.write_text(json.dumps(spec, indent=2) + "\n")
