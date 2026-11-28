"""Match local media with the independently versioned study transcripts and hashes."""

import json

from src.admission import file_hash

from .corpus import ROOT, WORK

SPEECH_FOLDERS = ("speech", "speech-meridiem-v2")


def verify_rows(split, role, rows, *, speech_folder="speech"):
    if speech_folder not in SPEECH_FOLDERS:
        raise ValueError("Unknown speech corpus")
    index = ROOT.parents[2] / "datasets/receptionist-v1"
    if role == "target_voice" and speech_folder == "speech-meridiem-v2":
        index = index / "meridiem-v2"
    path = index / (split + ".jsonl")
    admitted = {
        r["wav"]: r
        for r in map(json.loads, path.read_text().splitlines())
        if r["role"] == role
    }
    folder = "callers" if role == "input" else speech_folder
    root = WORK / folder / split
    expected_paths = {f"{folder}/{split}/{row['wav']}" for row in rows}
    if len(rows) != len(admitted) or expected_paths != admitted.keys():
        raise ValueError("Incorrect number of admitted rows")
    for row in rows:
        key = f"{folder}/{split}/{row['wav']}"
        ref = admitted[key]
        digest = file_hash(root / row["wav"])
        if role == "input":
            voice = ("kokoro-v1.0/" if "_" in row["speaker"] else "flite/") + row[
                "speaker"
            ]
        else:
            voice = "kokoro-v1.0/" + row["voice"]
        if (
            ref["sha256"] != digest
            or row["sha256"] != digest
            or ref["text"] != row["text"]
            or ref["split"] != split
            or row["split"] != split
            or ref["voice"] != voice
            or ref["language"] != "en"
            or row["language"] != "en"
        ):
            raise ValueError(f"Unadmitted study recording: {key}")
