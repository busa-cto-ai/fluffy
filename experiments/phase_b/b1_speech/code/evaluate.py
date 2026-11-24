"""Generate blind, free-running B1 outputs, then score independent listener transcripts."""

import argparse
import hashlib
import json
import random
import shutil
import unicodedata
import wave
from pathlib import Path
from types import SimpleNamespace

from experiments.phase_b.b1_speech.code.verify import verify_prompts
from src.codec import FRAME, RATE, MimiCodec
from src.replay import load_policy, replay_session


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def listening_copy(source, dest, voiced_ticks):
    """Keep the rendered reply intact and shorten only digital silence at the edges."""
    with wave.open(str(source)) as f:
        channels, width, rate, frames = f.getparams()[:4]
        if (channels, width, rate) != (1, 2, RATE):
            raise ValueError("Expected a 24 kHz mono PCM16 replay")
        pcm = f.readframes(frames)
    start, end = 0, frames
    if voiced_ticks:
        start = max(0, min(voiced_ticks) * FRAME - rate // 4)
        end = min(frames, (max(voiced_ticks) + 1) * FRAME + rate // 2)
        if any(pcm[: start * width]) or any(pcm[end * width :]):
            start, end = 0, frames
    with wave.open(str(dest), "wb") as f:
        f.setparams((channels, width, rate, 0, "NONE", "PCM"))
        f.writeframes(pcm[start * width : end * width])
    return [start, end]


def render(args):
    manifest = args.data / args.split / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    verify_prompts(manifest.parent, args.split, rows)
    random.Random(117).shuffle(rows)
    base = SimpleNamespace(
        checkpoint=args.checkpoint,
        device=args.device,
        role="",
        concepts="",
        revision_tick=[],
        no_tools=True,
        paced=args.paced,
    )
    model = load_policy(base)
    codec = MimiCodec(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    blind = args.out / "blind"
    blind.mkdir()
    listening = blind / "listening"
    listening.mkdir()
    pack = args.out / "pack.json"
    write(pack, {"scope": "b1", "documents": []})
    cases = []
    review = []
    for i, row in enumerate(rows):
        key = f"clip-{i:03d}"
        out = args.out / key
        out.mkdir()
        # Only the user channel and a fixed empty role/pack enter the generator.
        path = manifest.parent / row["user_wav"]
        opts = SimpleNamespace(**vars(base), input=path, pack=pack, out=out)
        log = replay_session(opts, model, codec)
        shutil.copyfile(out / "output.wav", blind / f"{key}.wav")
        window = listening_copy(
            out / "output.wav", listening / f"{key}.wav", log["voiced_ticks"]
        )
        review.append({"clip": key, "intelligible": None, "transcript": None})
        with wave.open(str(out / "output.wav")) as f, wave.open(str(path)) as user:
            assert f.getparams()[:4] == user.getparams()[:4]
        cases.append(
            {
                "clip": key,
                "session": row["session_id"],
                "expected": row["expected"],
                "prompt_end_tick": row["prompt_end_tick"],
                "frames": log["frames"],
                "voiced_ticks": log["voiced_ticks"],
                "listening_sample_interval": window,
                "deadline_misses": log["paced_deadline_misses"],
                "processing_over_period": log["processing_over_period"],
                "p95_ms": log["p95_processing_ms"],
            }
        )
    write(blind / "reviews.json", review)
    write(
        args.out / "panel.json",
        {
            "split": args.split,
            "device": args.device,
            "init": "checkpoint" if args.checkpoint else "random-small",
            "checkpoint_sha256": file_digest(args.checkpoint)
            if args.checkpoint
            else None,
            "manifest_sha256": file_digest(manifest),
            "cases": cases,
        },
    )
    return score(args.out)


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def score(out):
    panel = json.loads((out / "panel.json").read_text())
    cases = panel["cases"]
    forms = json.loads((out / "blind/reviews.json").read_text())
    reviews = {r["clip"]: r for r in forms}
    if len(forms) != len(reviews) or set(reviews) != {c["clip"] for c in cases}:
        raise ValueError("Listener form must contain one entry per clip")
    answers = [c for c in cases if c["expected"] is not None]
    controls = [c for c in cases if c["expected"] is None]
    intelligible = correct = reviewed = 0
    for c in answers:
        row = reviews[c["clip"]]
        if row["intelligible"] is None:
            continue
        if type(row["intelligible"]) is not bool or not isinstance(
            row["transcript"], str
        ):
            raise ValueError(
                "Each completed review needs a boolean and a verbatim transcript"
            )
        reviewed += 1
        intelligible += row["intelligible"]
        # Predeclared narrow task: score only an unambiguous single-word color.
        words = "".join(
            " " if unicodedata.category(ch).startswith("P") else ch
            for ch in row["transcript"].casefold()
        ).split()
        correct += row["intelligible"] and words == [c["expected"]]
    deadlines = [c["deadline_misses"] for c in cases]
    result = {
        "split": panel["split"],
        "checkpoint_sha256": panel["checkpoint_sha256"],
        "answer_cases": len(answers),
        "reviewed_answers": reviewed,
        "intelligible_answers": intelligible if reviewed else None,
        "correct_answers": correct if reviewed else None,
        "fully_reviewed": reviewed == len(answers),
        "silent_controls": sum(not c["voiced_ticks"] for c in controls),
        "control_cases": len(controls),
        "answers_voiced_before_question_ended": sum(
            any(t < c["prompt_end_tick"] for t in c["voiced_ticks"]) for c in answers
        ),
        "answers_with_voice_after_question": sum(
            any(t >= c["prompt_end_tick"] for t in c["voiced_ticks"]) for c in answers
        ),
        "frames": sum(c["frames"] for c in cases),
        "processing_over_80ms": sum(c["processing_over_period"] for c in cases),
        "paced_deadline_misses": None
        if any(t is None for t in deadlines)
        else sum(deadlines),
    }
    write(out / "scores.json", result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="which", required=True)
    r = sub.add_parser("render")
    r.add_argument("--data", type=Path, required=True)
    r.add_argument("--split", required=True, choices=("train", "heldout"))
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--paced", action="store_true")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--checkpoint", type=Path)
    g.add_argument("--untrained-smoke", action="store_true")
    s = sub.add_parser("score")
    s.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.which == "score":
        score(a.out)
    else:
        render(a)
