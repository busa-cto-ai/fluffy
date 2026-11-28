"""Restrict a frozen listener to independently timed frames on the diagnosed recordings."""

import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

from src.admission import file_hash
from src.codec import FRAME, RATE

from .callers import AcousticPolicy
from .corpus import DAYS, ROOT, WORK, write_json
from .listener_review import read
from .measure import tokens
from .proposal_data import CALLERS
from .voice import read_pcm
from .weekday_fit import DayReadout
from .weekday_replay import ARMS, weights
from .weekday_states import load, turns


def timestamps(run, device):
    directory = WORK.parent / "whisper-small.en"
    src = WORK / "callers" / CALLERS
    manifest = src / "manifest.json"
    provenance = {
        "inputs": file_hash(manifest),
        "whisper": file_hash(directory / "model.safetensors"),
        "generation": file_hash(directory / "generation_config.json"),
        "builder": file_hash(Path(__file__)),
    }
    dest = run / "weekday-asr-bounds.json"
    if dest.exists():
        label = read(dest)
        if label["provenance"] != provenance:
            raise ValueError("Word timestamps use different inputs")
        return label["rows"]
    model = WhisperForConditionalGeneration.from_pretrained(
        directory, local_files_only=True, attn_implementation="eager"
    )
    processor = WhisperProcessor.from_pretrained(directory, local_files_only=True)
    decoder = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=device,
    )
    rows = []
    for r in read(manifest):
        path = src / r["wav"]
        if file_hash(path) != r["sha256"]:
            raise ValueError("Caller waveform changed")
        output = decoder(
            str(path),
            return_timestamps="word",
            generate_kwargs={"num_beams": 1, "do_sample": False, "max_new_tokens": 40},
        )
        chunks = [
            w for w in output["chunks"] if tokens(w["text"]) == [DAYS[r["day"]].lower()]
        ]
        span = chunks[0]["timestamp"] if len(chunks) == 1 else None
        span = None if not span or None in span or span[1] <= span[0] else span
        rows.append(
            {
                "id": r["id"],
                "waveform": r["sha256"],
                "word_seconds": span,
                "transcript": output["text"],
            }
        )
    write_json(dest, {"provenance": provenance, "rows": rows})
    return rows


@torch.inference_mode()
def assess(run, device):
    timing = {r["id"]: r for r in timestamps(run, device)}
    states = load(run / "diagnostic.pt")
    heads = {}
    for name in ARMS:
        model = AcousticPolicy()
        model.load_state_dict(load(weights(run, name)))
        heads[name] = DayReadout(model).eval()
    out = []
    src = WORK / "callers" / CALLERS
    for q, x in zip(states["rows"], states["states"], strict=True):
        row = timing[q["id"]]
        item = {
            "id": q["id"],
            "speaker": q["speaker"],
            "expected": DAYS[q["day"]],
            "aligned": False,
        }
        out.append(item)
        if row["word_seconds"] is None:
            continue
        pcm = read_pcm(src / q["wav"])
        start, end = turns(np.pad(pcm, (0, -len(pcm) % FRAME)).reshape(-1, FRAME))[-1]
        if end - start != len(x) or q["sha256"] != row["waveform"]:
            raise ValueError("The scored listener frames changed")
        a, b = row["word_seconds"]
        ix = math.floor(a * RATE / FRAME) - start
        jx = math.ceil(b * RATE / FRAME) - start
        if not (0 <= ix < jx <= len(x)):
            continue
        item.update(aligned=True, arms={}, asr_word_seconds=[a, b])
        for name, head in heads.items():
            scores = head.pool(x).flatten()
            attention = scores.softmax(0)
            native = int(head.head(attention @ x).argmax())
            metrics = {"native": DAYS[native], "windows": {}}
            for lag in (-1, 0, 1):
                lo, hi = max(0, ix + lag), min(len(x), jx + 2 + lag)
                selected = x[lo:hi]
                weighted = scores[lo:hi].softmax(0) @ selected
                metrics["windows"][str(lag)] = {
                    "mass": float(attention[lo:hi].sum()),
                    "weighted": DAYS[int(head.head(weighted).argmax())],
                    "uniform": DAYS[int(head.head(selected.mean(0)).argmax())],
                }
            item["arms"][name] = metrics
    results = {}
    for name in ARMS:
        counts = defaultdict(Counter)
        masses = defaultdict(list)
        for r in out:
            if not r["aligned"]:
                continue
            v = r["arms"][name]
            right = v["native"] == r["expected"]
            for group in ("all", r["speaker"]):
                m = counts[group]
                m["aligned"] += 1
                m["native_correct"] += right
                for lag, w in v["windows"].items():
                    m["weighted_correct_shift_" + lag] += w["weighted"] == r["expected"]
                    m["uniform_correct_shift_" + lag] += w["uniform"] == r["expected"]
                win = v["windows"]["0"]
                m["native_errors_recovered_with_word"] += (
                    not right and win["weighted"] == r["expected"]
                )
                m["native_correct_lost_with_word"] += (
                    right and win["weighted"] != r["expected"]
                )
                masses[group, "correct" if right else "wrong"].append(win["mass"])
        results[name] = {k: dict(v) for k, v in counts.items()}
        for (k, kind), vals in masses.items():
            results[name][k]["median_mass_native_" + kind] = median(vals)
    detail = run / "word-restrictions.json"
    write_json(detail, out)
    write_json(
        ROOT / "results/weekday-word-probe.json",
        {
            "asr": file_hash(run / "weekday-asr-bounds.json"),
            "details": file_hash(detail),
            "recordings": len(out),
            "aligned": sum(r["aligned"] for r in out),
            "arms": results,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    assess(a.run, a.device)
