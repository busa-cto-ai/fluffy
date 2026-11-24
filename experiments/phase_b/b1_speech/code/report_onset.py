"""Collect matched waveform scores and verify quiet controls for the head-only fit."""

import argparse
import json
import wave
from pathlib import Path

from src.admission import file_hash

from .crossed_panel import EXPERIMENT
from .evaluate import write


def read(path):
    return json.loads(path.read_text())


def panel(score, checkpoint, manifest_hash):
    if (
        score["checkpoint_sha256"] != checkpoint
        or score["manifest_sha256"] != manifest_hash
    ):
        raise ValueError("Mismatched checkpoint or prompt manifest")
    rows = score["cases"]
    summary = score["summary"].values()
    return {
        "manifest_sha256": manifest_hash,
        "words": len(rows),
        "exact_words": sum(r["asr_exact"] for r in rows),
        "pairs": sum(g["pairs"] for g in summary),
        "exact_pairs": sum(g["asr_pairs"] for g in summary),
        "early_speech": sum(
            any(t < r["prompt_end_tick"] for t in r["voiced_ticks"]) for r in rows
        ),
        "quiet_answers": sum(not r["voiced_ticks"] for r in rows),
        "by_voice": score["summary"],
        "cases": [
            {
                k: r[k]
                for k in (
                    "session",
                    "expected",
                    "input_whisper",
                    "whisper",
                    "template",
                    "asr_exact",
                    "voiced_ticks",
                    "prompt_end_tick",
                    "listening_sha256",
                )
            }
            for r in rows
        ],
    }


def read_scores(root):
    score = read(root / "score.json")
    clips = {c["session_id"]: c["clip"] for c in read(root / "panel.json")["cases"]}
    for r in score["cases"]:
        if (
            file_hash(root / clips[r["session"]] / "listening.wav")
            != r["listening_sha256"]
        ):
            raise ValueError("Scored listening WAV changed")
    return score


def quiet_controls(root, checkpoint):
    data = read(root / "panel.json")
    if data["checkpoint_sha256"] != checkpoint:
        raise ValueError("Quiet controls use a different checkpoint")
    controls = []
    for c in data["cases"]:
        if c["expected"] is not None:
            continue
        wav = root / c["clip"] / "output.wav"
        with wave.open(str(wav)) as f:
            if not f.getnframes():
                raise ValueError("Missing control audio")
            silent = not any(f.readframes(f.getnframes()))
        controls.append(
            {
                "session": c["session"],
                "rendered_frames": c["frames"],
                "pcm_all_zero": silent,
                "wav_sha256": file_hash(wav),
            }
        )
    return controls


def collect(run):
    prior = EXPERIMENT / "results/phrasing-fit-01"
    parent = read(prior / "fit.json")
    fit = read(run / "fit/fit.json")
    if fit["parent_sha256"] != parent["checkpoint_sha256"]:
        raise ValueError("Unexpected parent")
    result = {"fit": fit, "arms": {}}
    fresh_hash = file_hash(EXPERIMENT / "data/onset-confirmation/manifest.jsonl")
    for name in ("parent", "ordinary", "weighted"):
        root = run / name
        fresh = read_scores(root / "fresh")
        checkpoint = (
            fit["parent_sha256"] if name == "parent" else fit["arms"][name]["sha256"]
        )
        if name == "parent":
            training = read(prior / "training.json")
            controls = parent["heldout_quiet_controls"]
        else:
            training = read_scores(root / "training")
            controls = quiet_controls(root / "controls", checkpoint)
        if {r["session"] for r in controls} != {"awb-listen", "silence-heldout"} or len(
            controls
        ) != 2:
            raise ValueError("Incomplete quiet controls")
        if (training["asr_revision"], training["asr_model"]) != (
            fresh["asr_revision"],
            fresh["asr_model"],
        ):
            raise ValueError("Different Whisper versions")
        result["arms"][name] = {
            "checkpoint_sha256": checkpoint,
            "asr_model": fresh["asr_model"],
            "asr_revision": fresh["asr_revision"],
            "controls": controls,
            "fresh": panel(fresh, checkpoint, fresh_hash),
            "training": panel(
                training, checkpoint, parent["train_manifest_additions_sha256"]
            ),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, collect(args.run))
