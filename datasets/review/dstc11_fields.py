"""Prepare a small development-only panel of actual spoken English turns from DSTC11."""

import hashlib
import io
import json
import re
import subprocess
import urllib.request
import wave
import zipfile
from pathlib import Path

import fsspec
import h5py
import numpy as np

from src.admission import file_hash

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work/receptionist/recorded-fields"
INDEX = ROOT / "datasets/receptionist-v1/dstc11-fields.json"
BASE = "https://storage.googleapis.com/gresearch/dstc11/"
MAPPING = "dev-dstc11.2022-07-27.txt"
ARCHIVE = "dev-dstc11.human-verbatim.2022-09-29.zip?generation=1664489596186200"
# Only the two self-contained full-hours questions and unambiguous controls.
# The other turns mentioning availability, multiple intents or candidate times are excluded.
TURNS = {
    448: "hours",
    2117: "hours",
    300: "unrelated",
    1506: "unrelated",
    2315: "unrelated",
    3853: "unrelated",
    4030: "unrelated",
    4379: "unrelated",
}


def prepare():
    folder = WORK / "dstc11"
    folder.mkdir(exist_ok=True, parents=True)
    mapping = WORK / "dev.txt"
    if not mapping.exists():
        with urllib.request.urlopen(BASE + MAPPING, timeout=45) as response:
            mapping.write_bytes(response.read())
    if (
        file_hash(mapping)
        != "3dbbc76989ff8157a9a166204e6b1c7efe9c24d57be2b00189bd4d17022b7d3f"
    ):
        raise ValueError("Unexpected DSTC11 development mapping")
    existing = json.loads(INDEX.read_text()) if INDEX.exists() else None
    if existing and all(
        (folder / r["wav"]).exists() and file_hash(folder / r["wav"]) == r["wav_sha256"]
        for r in existing["rows"]
    ):
        return
    rows = []
    with (
        fsspec.open(BASE + ARCHIVE, "rb", block_size=131072) as stream,
        zipfile.ZipFile(stream) as z,
    ):
        for line in mapping.read_text().splitlines():
            match = re.fullmatch(
                r"line_nr: (\d+) dialog_id: (\w+)\.json turn_id: (\d+) text: user: (.*?) state:.*",
                line,
            )
            if not match or int(match[1]) not in TURNS:
                continue
            number, dialogue, turn, text = match.groups()
            key = f"line_nr: {number} dialog_id: {dialogue}.json turn_id: {turn}"
            member = f"dev-dstc11.human-verbatim/{dialogue}.hd5"
            with h5py.File(io.BytesIO(z.read(member))) as h:
                audio = np.asarray(h[key]["audio"])
                hyp = str(h[key].attrs["hyp"])
            if audio.dtype != np.dtype("<i2") or audio.ndim != 1 or not audio.any():
                raise ValueError("Unexpected source PCM")
            raw = audio.tobytes()
            converted = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "s16le",
                    "-ar",
                    "16000",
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
                input=raw,
                stdout=subprocess.PIPE,
                check=True,
            ).stdout
            wav = folder / (number + ".wav")
            staging = wav.with_suffix(".part")
            with wave.open(str(staging), "wb") as w:
                w.setparams((1, 2, 24000, 0, "NONE", "PCM"))
                w.writeframes(bytes(2 * 3840) + converted + bytes(2 * 12000))
            staging.replace(wav)
            rows.append(
                {
                    "id": number,
                    "field": TURNS[int(number)],
                    "language": "en",
                    "split": "development",
                    "role": "caller",
                    "speaker": None,
                    "dialogue": dialogue,
                    "source_turn": int(turn),
                    "text": text,
                    "publisher_asr": hyp,
                    "member": member,
                    "native_pcm_sha256": hashlib.sha256(raw).hexdigest(),
                    "wav": wav.name,
                    "wav_sha256": file_hash(wav),
                }
            )
    if {int(r["id"]) for r in rows} != set(TURNS):
        raise ValueError("Incomplete development panel")
    spec = {
        "release": BASE + "dstc11_20221102a.html",
        "mapping": BASE + MAPPING,
        "mapping_sha256": file_hash(mapping),
        "archive": BASE + ARCHIVE,
        "use": "Local development evaluation only. Human-verbatim recording, unknown speaker identity.",
        "transform": "Full 16 kHz native caller turn resampled to 24 kHz PCM16 with 160 ms leading and 500 ms trailing silence.",
        "rows": rows,
    }
    if existing and existing != spec:
        raise ValueError("Recorded inventory differs")
    if not existing:
        INDEX.write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    prepare()
