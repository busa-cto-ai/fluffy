"""Audit the actual paired tracks, split boundaries and codec supervision before a fit."""

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import torch

from src.admission import Admission
from src.codec import FRAME, RATE
from src.model import Config
from src.prepare import CODEC
from src.trajectory import compile_session

REVIEW = Path(__file__).resolve().parents[4] / "datasets/review/first-fit.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_prompts(path, split, rows):
    admission = Admission()
    for row in rows:
        admission.source(
            path, row, {"paired"}, {"evaluation" if split == "heldout" else split}
        )
    reviewed = json.loads(REVIEW.read_text())["b1"]["english_prompt_sha256"][split]
    combined = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r["session_id"]):
        combined.update(row["session_id"].encode() + b"\0")
        combined.update(bytes.fromhex(digest(path / row["user_wav"])))
    if combined.hexdigest() != reviewed:
        raise ValueError(
            f"{split} user audio differs from the reviewed English scripts"
        )


def audio(path):
    with wave.open(str(path)) as f:
        assert f.getparams()[:3] == (1, 2, RATE)
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    return pcm.reshape(-1, FRAME)


def verify(root):
    split_hashes = {}
    admission = Admission()
    reviewed = json.loads(REVIEW.read_text())["b1"]["samples"]
    answers = {
        row["expected_color"]: row["unique_pcm_sha256"]
        for row in reviewed
        if row["role"] == "assistant"
    }
    if set(answers) != {"red", "blue"}:
        raise ValueError("Missing reviewed SLT answer waveforms")
    result = {"codec": CODEC, "language": "en", "assistant_voice": "slt", "splits": {}}
    for split in ("train", "heldout"):
        path = root / split
        manifest = path / "manifest.jsonl"
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        verify_prompts(path, split, rows)
        index = json.loads((path / "codec/index.json").read_text())
        admission.codec(
            index["sessions"], "evaluation" if split == "heldout" else split, "paired"
        )
        assert index["codec"] == CODEC
        entries = {entry["session_id"]: entry for entry in index["sessions"]}
        assert len(rows) == len(entries) == len(index["sessions"]) and set(entries) == {
            r["session_id"] for r in rows
        }
        pairs = {}
        waves = set()
        count = voiced = controls = 0
        for row in rows:
            entry = entries[row["session_id"]]
            shard = path / "codec" / entry["file"]
            assert digest(shard) == entry["sha256"]
            sample = torch.load(shard, weights_only=True)
            batch = compile_session(sample, Config())
            user = audio(path / row["user_wav"])
            assistant = audio(path / row["assistant_wav"])
            waves.add(digest(path / row["user_wav"]))
            assert entry["ticks"] == len(user) == len(assistant)
            assert (
                sample["codec"] == CODEC
                and sample["session_id"] == row["session_id"]
                and not sample["actions"]
                and not sample["events"]
            )
            assert not sample["role"]["instruction"] and not sample["pack"]["documents"]
            assert sample["user"].shape == sample["assistant"].shape == (len(user), 8)
            assert torch.equal(
                torch.from_numpy((assistant != 0).any(axis=1)), batch["active"].bool()
            )
            count += len(user)
            voiced += int(batch["active"].sum())
            if row["expected"] is None:
                assert not assistant.any()
                controls += 1
            else:
                pcm = assistant.ravel()
                indices = np.flatnonzero(pcm)
                if not len(indices) or hashlib.sha256(
                    pcm[indices[0] : indices[-1] + 1].tobytes()
                ).hexdigest() != answers.get(row["expected"]):
                    raise ValueError(
                        f"Unreviewed assistant waveform in {row['session_id']}"
                    )
                end = row["prompt_end_tick"]
                assert (
                    end > 0
                    and not user[end:].any()
                    and not assistant[:end].any()
                    and assistant[end:].any()
                )
                group = (row["speaker"], row["family"])
                colors = pairs.setdefault(group, {})
                assert row["expected"] not in colors
                colors[row["expected"]] = (user, end, row["speech_intervals"][0][0])
        for pair in pairs.values():
            assert set(pair) == {"red", "blue"}
            a, end, start = pair["red"]
            b, end2, start2 = pair["blue"]
            assert a.shape == b.shape and (end, start) == (end2, start2)
            assert not np.array_equal(a, b) and np.array_equal(
                a[end - 4 :], b[end - 4 :]
            )
        speakers = sorted({row["speaker"] for row in rows if row["speaker"]})
        families = sorted({row["family"] for row in rows})
        split_hashes[split] = waves
        result["splits"][split] = {
            "sessions": len(rows),
            "pairs": len(pairs),
            "controls": controls,
            "speakers": speakers,
            "families": families,
            "ticks": count,
            "voiced_target_ticks": voiced,
            "seconds": count * FRAME / RATE,
            "index_sha256": digest(path / "codec/index.json"),
            "manifest_sha256": digest(manifest),
        }
    train, test = result["splits"].values()
    for field in ("speakers", "families"):
        assert set(train[field]).isdisjoint(test[field])
    assert split_hashes["train"].isdisjoint(split_hashes["heldout"])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    output = json.dumps(verify(args.data), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output)
    print(output, end="")
