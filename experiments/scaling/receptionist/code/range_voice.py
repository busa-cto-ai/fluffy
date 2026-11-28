"""Measure caller-wave prosody and test fifteen versus fifty with independent controls."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .carrier_errors import value_words
from .corpus import ROOT, WORK, write_json
from .decision_voice import metrics
from .governing_clock_words import normalize_clock
from .hours_review import score_signal
from .listener_review import read
from .reasoning_data import BASE
from .schedule_voice_eval import reconstruct
from .telephone_audit import references
from .voice import Speaker, read_pcm
from .voice_text import reply

COMBINED = Path("runs/receptionist-minute-curriculum-01/combined/voice.pt")


@torch.inference_mode()
def audit(run, device):
    calls = run / "calls/ranges/turns.json"
    prov = read(ROOT / "results/clock-range-calls-ranges.json")
    if (
        file_hash(calls) != prov["traces"]
        or file_hash(BASE / "voice.pt") != prov["weights"]["voice"]
    ):
        raise ValueError("Wrong source call audio")
    actual = {}
    for r in read(calls):
        ev = [e for e in r["events"] if e["kind"] == "grounded"]
        if len(ev) != 1:
            raise ValueError("Missing speech plan")
        p = calls.parent / r["wav"]
        if file_hash(p) != r["sha256"]:
            raise ValueError("Waveform changed")
        actual.setdefault(ev[0]["label"], p)
    contrasts = {
        (f, h, m): reply(f, f"{h:02d}:{m:02d}")
        for f in (0, 1)
        for h in (8, 10, 11, 12, 20, 22, 23, 0)
        for m in (15, 50)
    }
    refs = references(run, set(actual) | set(contrasts.values()))
    folder = run / "voice-audit"
    folder.mkdir(exist_ok=True)
    scans = folder / "asr"
    scans.mkdir(exist_ok=True)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    primary = Speaker(
        BASE / "voice.pt", device, codec_weights=BASE / "mimi.safetensors"
    )
    other = Speaker(COMBINED, device, codec=primary.codec)
    summaries = defaultdict(Counter)
    prosody = {}
    rows = {}
    cache = {}
    for i, text in enumerate(sorted(refs["rows"])):
        ref = run / "prosody-references" / refs["rows"][text]["wav"]
        pcm = read_pcm(ref)
        paths = {"reference": ref}
        for mode, sound in [("mimi", reconstruct(primary.codec, pcm))]:
            p = folder / f"{i:03}-{mode}.wav"
            write_wav(p, sound)
            paths[mode] = p
        if text in contrasts.values():
            for mode, speaker in [("candidate05", primary), ("combined", other)]:
                p = folder / f"{i:03}-{mode}.wav"
                write_wav(p, torch.cat(list(speaker.chunks(text))).numpy())
                paths[mode] = p
        if text in actual:
            paths["call"] = actual[text]
            prosody[text] = {
                mode: metrics(path, ref)
                for mode, path in [("rendered", actual[text]), ("mimi", paths["mimi"])]
            }
        rows[text] = {}
        for mode, path in paths.items():
            heard = score_signal(read_pcm(path), asr, cache, scans)
            correct = value_words(normalize_clock(heard)) == value_words(text)
            rows[text][mode] = {
                "heard": heard,
                "correct_value": correct,
                "sha256": file_hash(path),
                "wav": str(path.relative_to(run)),
            }
            if text in contrasts.values():
                summaries[mode].update(phrases=1, correct=correct)
    for mode in ("reference", "mimi", "candidate05", "combined"):
        for f, h, m in contrasts:
            if m == 15:
                pair = [
                    rows[contrasts[f, h, j]][mode]["correct_value"] for j in (15, 50)
                ]
                summaries[mode].update(pairs=1, both=sum(pair) == 2)
    statistics = {
        mode: {
            metric: median(row[mode][metric] for row in prosody.values())
            for metric in ("duration_ratio", "f0_contour_correlation", "aligned_mel_db")
        }
        for mode in ("rendered", "mimi")
    }
    dest = folder / "observations.json"
    write_json(dest, {"transcripts": rows, "prosody": prosody})
    write_json(
        ROOT / "results/clock-range-voice.json",
        {
            "weights": {
                "candidate05": file_hash(BASE / "voice.pt"),
                "combined": file_hash(COMBINED),
            },
            "source": file_hash(calls),
            "references": file_hash(run / "prosody-references/manifest.json"),
            "code": file_hash(Path(__file__)),
            "distinct_call_plans": len(actual),
            "scores": summaries,
            "median_per_call_plan": statistics,
            "observations": file_hash(dest),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    audit(a.run, a.device)
