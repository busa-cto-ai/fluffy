"""Compare actual answers from the decision-reader calls with same-text voice references."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash

from .admission import verify_rows
from .clause_data import FOLDER
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .measure import prosody
from .reasoning_data import BASE
from .schedule_voice_eval import reconstruct
from .schedule_voice_review import sustained
from .voice import Speaker, read_pcm
from .voice_report import aligned_error, spectrum
from .voice_text import UNKNOWN


def metrics(path, ref):
    pred, lo, hi = sustained(read_pcm(path))
    target, a, b = sustained(read_pcm(ref))
    return prosody(pred, target) | {
        "duration_ratio": (hi - lo) / (b - a),
        "aligned_mel_db": aligned_error(spectrum(path), spectrum(ref)),
    }


@torch.inference_mode()
def audit(run, device):
    source = ROOT / "results/decision-factors-calls-factors-37.json"
    calls = read(source)
    folder = run / "named/factors-37"
    refs = {}
    for split in ("development", "train"):
        directory = WORK / FOLDER / split
        rows = read(directory / "manifest.json")
        verify_rows(split, "target_voice", rows, speech_folder=FOLDER)
        for row in rows:
            if split == "development" or row["text"] == UNKNOWN:
                refs[row["text"]] = directory / row["wav"]
    by_text = defaultdict(dict)
    match = 0
    turns = 0
    for key, digest in calls["recordings"].items():
        f = folder / key / "turns.json"
        if file_hash(f) != digest:
            raise ValueError("Caller traces changed")
        for t in read(f):
            (ev,) = [e for e in t["events"] if e["kind"] == "grounded"]
            wave = f.parent / (t["edit"] + ".wav")
            if file_hash(wave) != t["audio"]:
                raise ValueError("Spoken answer changed")
            pcm = read_pcm(wave)
            sound = np.flatnonzero(pcm)
            if not len(sound):
                raise ValueError("No speech output")
            active_digest = hashlib.sha256(
                pcm[sound[0] : sound[-1] + 1].tobytes()
            ).hexdigest()
            by_text[ev["label"]].setdefault(active_digest, wave)
            match += int(t["score"]["matches_plan"])
            turns += 1
    dest = run / "prosody"
    dest.mkdir(exist_ok=True)
    speaker = Speaker(
        BASE / "voice.pt", device, codec_weights=BASE / "mimi.safetensors"
    )
    if file_hash(BASE / "voice.pt") != calls["conditions"]["weights"]["voice"]:
        raise ValueError("Different single output voice")
    results = {}
    for i, (text, waves) in enumerate(sorted(by_text.items())):
        if text not in refs:
            raise ValueError("Missing independent same-text reference for " + text)
        ref = refs[text]
        path = dest / f"mimi-{i:03d}.wav"
        write_wav(path, reconstruct(speaker.codec, read_pcm(ref)))
        candidates = [metrics(w, ref) for w in waves.values()]
        results[text] = {
            "variants": len(waves),
            "reference": file_hash(ref),
            "mimi_sha256": file_hash(path),
            "mimi": metrics(path, ref),
            "rendered_to_mimi_mel_db": median(
                aligned_error(spectrum(w), spectrum(path)) for w in waves.values()
            ),
            "rendered": {
                k: median(v[k] for v in candidates)
                for k in ("duration_ratio", "f0_contour_correlation", "aligned_mel_db")
            },
        }
    summary = {
        arm: {
            k: median(v[arm][k] for v in results.values())
            for k in ("duration_ratio", "f0_contour_correlation", "aligned_mel_db")
        }
        for arm in ("mimi", "rendered")
    }
    write_json(
        ROOT / "results/decision-factors-voice.json",
        {
            "source": file_hash(source),
            "code": file_hash(Path(__file__)),
            "turns": turns,
            "whisper_matches_plan": match,
            "distinct_plans": len(results),
            "median_rendered_to_mimi_mel_db": median(
                v["rendered_to_mimi_mel_db"] for v in results.values()
            ),
            "per_plan_medians": summary,
            "phrases": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    audit(args.run, args.device)
