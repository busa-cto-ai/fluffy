"""Prepare caller-side English branch-hour requests from the pinned HarperValleyBank release."""

import argparse
import hashlib
import json
import re
import subprocess
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "work/receptionist/human-fields"
INDEX = ROOT / "datasets/receptionist-v1/harper-hours.json"
UPSTREAM = "https://github.com/cricketclub/gridspace-stanford-harper-valley"
COMMIT = "0bd721e877c4a85d8c13ff837e68661ea6200a98"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def select(repo):
    head = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    if head != COMMIT:
        raise ValueError("Unexpected HarperValleyBank revision")
    selected = {}
    for path in sorted((repo / "data/metadata").glob("*.json")):
        meta = json.loads(path.read_text())
        if not any(task["task_type"] == "get branch hours" for task in meta["tasks"]):
            continue
        speaker = meta["caller"]["speaker_id"]
        if speaker in selected:
            continue
        transcript = repo / "data/transcript" / path.name
        turns = [
            t
            for t in json.loads(transcript.read_text())
            if t["speaker_role"] == "caller"
        ]
        for i, t in enumerate(turns):
            s = t["human_transcript"]
            if not re.search(r"\blocal branch hours\b", s) or re.search(
                r"\b(this is|name|account|thank|card|transfer|balance)\b", s
            ):
                continue
            start, end = t["start_ms"], t["start_ms"] + t["duration_ms"]
            left = turns[i - 1] if i else None
            # Up to 200 ms of real context, stopping at adjacent caller turns.
            onset = max(
                0, start - 200, left["start_ms"] + left["duration_ms"] if left else 0
            )
            offset = min(
                end + 200, turns[i + 1]["start_ms"] if i + 1 < len(turns) else end + 200
            )
            if onset > start or offset < end:
                continue
            selected[speaker] = {
                "id": path.stem,
                "speaker": speaker,
                "text": s,
                "language": "en",
                "segment_index": t["index"],
                "start_ms": start,
                "duration_ms": t["duration_ms"],
                "crop_ms": [onset, offset],
                "transcript_sha256": sha(transcript.read_bytes()),
                "metadata_sha256": sha(path.read_bytes()),
            }
            break
    return list(selected.values())


def prepare(row, *, directory="clips"):
    sid = row["id"]
    if not re.fullmatch("[0-9a-f]{16}", sid):
        raise ValueError("Unexpected source id")
    raw, wav = BASE / "source" / (sid + ".wav"), BASE / directory / (sid + ".wav")
    for dest in (raw, wav):
        dest.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        url = f"https://raw.githubusercontent.com/cricketclub/gridspace-stanford-harper-valley/{COMMIT}/data/audio/caller/{sid}.wav"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        tmp = raw.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(raw)
    data = raw.read_bytes()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if blob != row["blob"] or (
        "source_sha256" in row and sha(data) != row["source_sha256"]
    ):
        raise ValueError(f"Caller channel changed for {sid}")
    with wave.open(str(raw)) as rd:
        if (rd.getframerate(), rd.getnchannels(), rd.getsampwidth()) != (8000, 1, 2):
            raise ValueError(f"Unexpected telephone audio format for {sid}")
        a, b = [t * 8 for t in row["crop_ms"]]
        rd.setpos(a)
        samples = rd.readframes(b - a)
        if len(samples) != 2 * (b - a):
            raise ValueError("Incomplete caller crop")
    converted = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "s16le",
            "-ar",
            "8000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-ar",
            "24000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=samples,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    tmp = wav.with_suffix(".partial")
    with wave.open(str(tmp), "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", "PCM"))
        out.writeframes(bytes(2 * 3840) + converted + bytes(2 * 12000))
    digest = sha(tmp.read_bytes())
    if "wav_sha256" in row and digest != row["wav_sha256"]:
        raise ValueError("Prepared PCM differs from the admitted recording")
    tmp.replace(wav)
    return {**row, "source_sha256": sha(data), "wav_sha256": digest}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--index-from",
        type=Path,
        help="Initialize the reviewed inventory from an upstream sparse checkout.",
    )
    args = p.parse_args()
    if args.index_from:
        rows = select(args.index_from)
        for row in rows:
            path = "data/audio/caller/" + row["id"] + ".wav"
            row["blob"] = subprocess.check_output(
                ["git", "-C", args.index_from, "rev-parse", f"HEAD:{path}"], text=True
            ).strip()
    else:
        rows = json.loads(INDEX.read_text())["rows"]
    with ThreadPoolExecutor(max_workers=4) as ex:
        prepared = list(ex.map(prepare, rows))
    if args.index_from:
        manifest = {
            "source": "Gridspace-Stanford HarperValleyBank",
            "attribution": "Mike Wu, Jonathan Nafziger, Anthony Scodary and Andrew Maas",
            "url": UPSTREAM,
            "revision": COMMIT,
            "license": "CC BY 4.0",
            "license_url": UPSTREAM + "/blob/" + COMMIT + "/LICENSE",
            "split": "development",
            "use": "English caller input only. General branch hours request, with both boundaries requested. One recording per corpus speaker. No assistant references or handbook labels taken from the call.",
            "transform": "Crop the caller channel using source offsets and up to 200 ms of nonoverlapping context, resample 8 to 24 kHz mono PCM16, prepend 160 ms and append 500 ms of digital silence.",
            "rows": prepared,
        }
        if INDEX.exists() and json.loads(INDEX.read_text()) != manifest:
            raise ValueError("Reviewed inventory already exists with different inputs")
        if not INDEX.exists():
            INDEX.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Verified {len(prepared)} caller recordings")


if __name__ == "__main__":
    main()
