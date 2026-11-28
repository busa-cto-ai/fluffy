"""Transcribe streamed, decoded answers and compare timing, pitch and spectrum to complete references."""

import argparse
import fcntl
from pathlib import Path
from statistics import median

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME

from .admission import verify_rows
from .carrier_errors import value_words
from .clause_data import FOLDER
from .corpus import ROOT, WORK, write_json
from .governing_clock_words import normalize_clock
from .listener_review import read
from .measure import prosody, tokens
from .reasoning_data import BASE
from .schedule_voice_data import ANCHORS, pairs
from .schedule_voice_fit import admitted
from .voice import Speaker, read_pcm
from .voice_report import aligned_error, spectrum
from .voice_text import UNKNOWN, reply


def score_words(heard, target):
    heard = normalize_clock(heard)
    return {
        "exact": tokens(heard) == tokens(target),
        "values": value_words(heard) == value_words(target)
        if target != UNKNOWN
        else tokens(heard) == tokens(target),
    }


def summary(records):
    result = {
        "utterances": len(records),
        "exact": sum(v["exact"] for v in records),
        "values": sum(v["values"] for v in records),
    }
    for k in (
        "duration_ratio",
        "f0_contour_correlation",
        "median_f0_error_semitones",
        "aligned_mel_db",
    ):
        vals = [v[k] for v in records if k in v]
        if vals:
            result[k] = median(vals)
            result[k + "_n"] = len(vals)
    return result


def decode(speaker, codes):
    return np.concatenate([t.numpy() for t in speaker.decode(codes)])


def reconstruct(codec, pcm):
    signal = np.pad(pcm, (0, -len(pcm) % FRAME))
    with codec.stream():
        blocks = [
            codec.encode_decode(b.tobytes())[0] for b in signal.reshape(-1, FRAME)
        ]
    return np.frombuffer(b"".join(blocks), dtype="<i2")


def selections(speaker):
    root, rows = admitted("development", speaker.lexicon)
    for i, (pair, row) in enumerate(zip(pairs("development"), rows, strict=True)):
        yield (
            "pair",
            i,
            row,
            root / row["wav"],
            [reply(j, x) for j, x in enumerate(pair)],
            pair in ANCHORS,
        )
    for split in ("development", "train"):
        root = WORK / FOLDER / split
        rows = read(root / "manifest.json")
        verify_rows(split, "target_voice", rows, speech_folder=FOLDER)
        for i, row in enumerate(rows):
            if split == "train" and row["text"] != UNKNOWN:
                continue
            yield (
                ("single" if split == "development" else "abstention"),
                i,
                row,
                root / row["wav"],
                [row["text"]],
                False,
            )


@torch.inference_mode()
def run_eval(run, arm, device):
    trained = arm in ("separate", "together")
    weight = run / arm / "voice.pt" if trained else BASE / "voice.pt"
    digest = file_hash(weight)
    if (
        trained
        and digest
        != read(ROOT / f"results/schedule-voice-fit-{arm}.json")["voice_sha256"]
    ):
        raise ValueError("Different schedule voice")
    speaker = Speaker(weight, device, codec_weights=BASE / "mimi.safetensors")
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    dest = run / "eval" / arm
    dest.mkdir(parents=True, exist_ok=True)
    weights = {
        "voice": digest,
        "mimi": file_hash(BASE / "mimi.safetensors"),
        "scorer": file_hash(Path(__file__)),
        "whisper": file_hash(WORK.parent / "whisper-small.en/model.safetensors"),
    }
    marker = dest / "conditions.json"
    if marker.exists() and read(marker) != weights:
        raise ValueError("Different acoustic evaluation conditions")
    write_json(marker, weights)
    groups = {}
    for group, i, row, path, clauses, anchor in selections(speaker):
        modes = ("separate", "together") if group == "pair" else ("single",)
        if arm == "controls":
            if group != "pair":
                continue
            modes = ("reference", "mimi")
        ref = read_pcm(path)
        specref = spectrum(path) if group == "pair" else None
        for mode in modes:
            key = f"{group}-{i:03d}-{mode}"
            out = dest / (key + ".wav")
            score = dest / (key + ".json")
            if score.exists():
                v = read(score)
                if v["sha256"] != file_hash(out) or v["reference"] != row["sha256"]:
                    raise ValueError("Changed output or reference")
            else:
                if mode == "reference":
                    pcm = ref
                elif mode == "mimi":
                    pcm = reconstruct(speaker.codec, ref)
                elif mode == "separate":
                    pcm = decode(
                        speaker,
                        torch.cat([speaker.prepare(s) for s in clauses], dim=-1),
                    )
                else:
                    pcm = decode(speaker, speaker.prepare(row["text"]))
                write_wav(out, pcm)
                heard = asr(out)
                v = {
                    "text": row["text"],
                    "heard": heard,
                    "sha256": file_hash(out),
                    "reference": row["sha256"],
                    "anchor": anchor,
                    **score_words(heard, row["text"]),
                }
                if group == "pair":
                    v.update(prosody(pcm, ref))
                    v["aligned_mel_db"] = aligned_error(spectrum(out), specref)
                write_json(score.with_suffix(".partial"), v)
                score.with_suffix(".partial").replace(score)
            groups.setdefault(group + "-" + mode, []).append(v)
    write_json(
        ROOT / f"results/schedule-voice-eval-{arm}.json",
        {
            "provenance": weights,
            "counts": {k: summary(v) for k, v in groups.items()},
            "anchors": {
                k: [
                    {"text": r["text"], "heard": r["heard"], "output": r["sha256"]}
                    for r in v
                    if r["anchor"]
                ]
                for k, v in groups.items()
                if k.startswith("pair")
            },
            "fresh_pairs": {
                k: summary([r for r in v if not r["anchor"]])
                for k, v in groups.items()
                if k.startswith("pair")
            },
            "cases": {
                k: [
                    {"text": r["text"], "heard": r["heard"], "sha256": r["sha256"]}
                    for r in v
                ]
                for k, v in groups.items()
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=("controls", "parent", "separate", "together"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / ("eval-" + a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run_eval(a.run, a.arm, a.device)
