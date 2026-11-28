"""Measure spoken time values, conversational transfer and retrieval with fixed voice checkpoints."""

import argparse
import asyncio
import fcntl
from collections import defaultdict
from pathlib import Path

import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .corpus import ROOT, WORK, write_json
from .hours_data import HUMAN
from .listener_review import read
from .measure import prosody
from .minute_curriculum_data import FRESH, design
from .minute_curriculum_fit import ARMS, PARENT, admitted
from .reasoning_data import BASE
from .recorded_fields import PARENT_RUN
from .schedule_voice_calls import run_calls
from .schedule_voice_eval import decode, reconstruct, score_words, selections, summary
from .schedule_voice_minutes import evaluate
from .schedule_voice_read_minutes import edited_minutes
from .schedule_voice_review import sustained
from .schedule_voice_transfer import assess
from .telephone_browser import replay_editions
from .voice import Speaker, read_pcm
from .voice_text import reply


def checkpoint(run, arm):
    if arm in ("start", "controls"):
        path = PARENT
        expected = read(ROOT / "results/schedule-voice-fit-separate.json")[
            "voice_sha256"
        ]
    else:
        path = run / arm / "voice.pt"
        expected = read(ROOT / f"results/minute-curriculum-fit-{arm}.json")["voice"]
    if file_hash(path) != expected:
        raise ValueError("Different voice checkpoint")
    return path


def examples(speaker, controls):
    root, rows = admitted(FRESH)
    for i, ((field, value), row) in enumerate(zip(design()[FRESH], rows, strict=True)):
        if (
            row["text"] != reply(field, value)
            or speaker.phones(row["text"]) != row["phones"]
        ):
            raise ValueError("Fresh clock or pronunciation differs")
        yield "fresh", i, row, root / row["wav"], [row["text"]]
    if not controls:
        for group, i, row, path, clauses, _ in selections(speaker):
            yield group, i, row, path, clauses


@torch.inference_mode()
def clocks(run, arm, device):
    voice = checkpoint(run, arm)
    codec = BASE / "mimi.safetensors"
    speaker = Speaker(voice, device, codec_weights=codec)
    whisper = WORK.parent / "whisper-small.en"
    asr = load_transcriber(whisper, device)
    folder = run / "clock-audio" / arm
    folder.mkdir(parents=True, exist_ok=True)
    conditions = {
        "voice": file_hash(voice),
        "mimi": file_hash(codec),
        "whisper": file_hash(whisper / "model.safetensors"),
        "evaluator": file_hash(Path(__file__)),
    }
    marker = folder / "conditions.json"
    if marker.exists() and read(marker) != conditions:
        raise ValueError("Clock evaluation inputs changed")
    write_json(marker, conditions)
    groups = defaultdict(list)
    for group, i, row, source, clauses in examples(speaker, arm == "controls"):
        for mode in ("clean", "mimi") if arm == "controls" else ("voice",):
            wav = folder / f"{group}-{i:03d}-{mode}.wav"
            saved = wav.with_suffix(".json")
            if saved.exists():
                record = read(saved)
                if (record["reference"], record["output"], record["text"]) != (
                    row["sha256"],
                    file_hash(wav),
                    row["text"],
                ):
                    raise ValueError("Mismatched cached audio")
            else:
                ref = read_pcm(source)
                if mode == "clean":
                    pcm = ref
                elif mode == "mimi":
                    pcm = reconstruct(speaker.codec, ref)
                else:
                    pcm = decode(
                        speaker,
                        torch.cat([speaker.prepare(s) for s in clauses], dim=-1),
                    )
                write_wav(wav, pcm)
                heard = asr(wav)
                record = {
                    "text": row["text"],
                    "heard": heard,
                    "output": file_hash(wav),
                    "reference": row["sha256"],
                    **score_words(heard, row["text"]),
                }
                if group == "fresh":
                    pred, lo, hi = sustained(pcm)
                    target, a, b = sustained(ref)
                    record.update(
                        prosody(pred, target), duration_ratio=(hi - lo) / (b - a)
                    )
                stage = saved.with_suffix(".partial")
                write_json(stage, record)
                stage.replace(saved)
            groups[group + "-" + mode].append(record)
    write_json(
        ROOT / f"results/minute-curriculum-clocks-{arm}.json",
        {
            "provenance": conditions,
            "scores": {k: summary(v) for k, v in groups.items()},
            "trials": groups,
        },
    )


async def browser(run, arm, device):
    caller = next(r for r in read(HUMAN)["rows"] if r["id"] == "0ade4b6adcf941f0")
    result = await replay_editions(
        PARENT_RUN,
        "lexical",
        device,
        [caller],
        list(edited_minutes()),
        checkpoint(run, arm),
        run / "paced" / arm,
        whole=False,
    )
    write_json(ROOT / f"results/minute-curriculum-browser-{arm}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("arm", choices=("controls", "start", *ARMS))
    parser.add_argument(
        "part", choices=("clocks", "offgrid", "confirmations", "calls", "browser")
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.arm not in ARMS and args.part != "clocks":
        parser.error("Use the original schedule study for the other controls")
    with (args.run / f"eval-{args.arm}-{args.part}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        checkpoint(args.run, args.arm)
        if args.part == "browser":
            asyncio.run(browser(args.run, args.arm, args.device))
        else:
            {
                "clocks": clocks,
                "offgrid": evaluate,
                "confirmations": assess,
                "calls": run_calls,
            }[args.part](args.run, args.arm, args.device)
