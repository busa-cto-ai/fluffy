"""Separate duration prediction from acoustic prediction using development references."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .corpus import WORK, write_json
from .measure import edits, tokens
from .voice import Speaker


@torch.inference_mode()
def run(parent, report, dest, device):
    dest.mkdir(parents=True, exist_ok=False)
    records = json.loads(report.read_text())
    if records["split"] != "development" or records["voice_sha256"] != file_hash(
        parent
    ):
        raise ValueError(
            "Expected the development listening report for this exact checkpoint"
        )
    speaker = Speaker(parent, device)
    asr = load_transcriber(Path("work/whisper-small.en"), device)
    sources = {}
    for split in ("development", "train"):
        sources.update(
            {
                r["text"]: r
                for r in json.loads(
                    (WORK / "speech" / split / "manifest.json").read_text()
                )
            }
        )
    metrics = []
    for i, case in enumerate(records["phrases"]):
        text = case["text"]
        row = sources[text]
        ids = speaker.phones(text)
        assert ids == row["phones"]
        phones = torch.tensor([ids], device=device)
        state, logdur, _ = speaker.model.timings(
            phones, torch.tensor([len(ids)], device=device)
        )
        duration = torch.tensor([row["durations"]], dtype=torch.float32, device=device)
        predicted = logdur.exp().round().clamp(1, 40)
        codes = speaker.model.codes_from_timing(state, duration, speaker.codec)
        signal = np.concatenate([p.numpy() for p in speaker.decode(codes)])
        path = dest / f"{i:02}-oracle-durations.wav"
        write_wav(path, signal)
        heard = asr(path)
        normal = case["conditions"]["generated"]["transcript"]
        metrics.append(
            {
                "text": text,
                "predicted_timing_transcript": normal,
                "oracle_timing_transcript": heard,
                "predicted_timing_errors": edits(tokens(text), tokens(normal)),
                "oracle_timing_errors": edits(tokens(text), tokens(heard)),
                "mean_phone_boundary_error_ms": float(
                    (predicted - duration).cumsum(1).abs().mean() * 25
                ),
            }
        )
    summary = {
        k: sum(r[k] == 0 for r in metrics)
        for k in ("predicted_timing_errors", "oracle_timing_errors")
    }
    write_json(
        dest / "report.json",
        {
            "split": "development",
            "voice_sha256": file_hash(parent),
            "total": len(metrics),
            "exact": summary,
            "rows": metrics,
        },
    )
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args.parent, args.report, args.dest, args.device)
