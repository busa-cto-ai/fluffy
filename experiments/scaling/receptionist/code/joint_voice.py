"""Compare the actual joint-reader replies with same-text American-English references."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash

from .corpus import ROOT, write_json
from .decision_voice import metrics
from .governing_clock_words import normalize_clock
from .listener_review import read
from .measure import tokens
from .reasoning_data import BASE
from .schedule_voice_eval import reconstruct
from .telephone_audit import references
from .voice import Speaker, read_pcm


@torch.inference_mode()
def audit(run, device):
    arm = "joint-37"
    sets = [
        ("single", run / "calls" / arm / "turns.json", "joint-hours-calls-" + arm),
        (
            "telephone",
            run / "human/office-supplied" / arm / "turns.json",
            "joint-hours-human-office-supplied-" + arm,
        ),
    ]
    examples = defaultdict(dict)
    counts = defaultdict(Counter)
    manifests = {}
    for cohort, path, title in sets:
        meta = read(ROOT / f"results/{title}.json")
        if file_hash(path) != meta["traces"] or meta["weights"]["voice"] != file_hash(
            BASE / "voice.pt"
        ):
            raise ValueError("Reader calls changed")
        manifests[cohort] = meta["traces"]
        for row in read(path):
            events = [e for e in row["events"] if e["kind"] == "grounded"]
            counts[cohort]["requests"] += 1
            if len(events) != 1:
                continue
            (event,) = events
            label = event["label"]
            counts[cohort].update(
                single_turn=1,
                whisper_matches_plan=tokens(normalize_clock(row["heard"]))
                == tokens(label),
            )
            wav = path.parent / row["wav"]
            if file_hash(wav) != row["sha256"]:
                raise ValueError("Changed call PCM")
            group = (
                "combined"
                if event.get("spoken_clauses")
                else ("abstention" if label == "I don't know." else "single")
            )
            examples[group].setdefault(label, wav)
    refs = references(run, {k for group in examples.values() for k in group})
    model = Speaker(BASE / "voice.pt", device, codec_weights=BASE / "mimi.safetensors")
    dest = run / "voice"
    dest.mkdir(exist_ok=True)
    rows = {}
    aggregate = {}
    for group, texts in examples.items():
        rows[group] = {}
        for i, (text, wav) in enumerate(sorted(texts.items())):
            ref = run / "prosody-references" / refs["rows"][text]["wav"]
            ctrl = dest / f"{group}-{i:03d}.wav"
            write_wav(ctrl, reconstruct(model.codec, read_pcm(ref)))
            rows[group][text] = {
                "wav": str(wav.relative_to(run)),
                "source": file_hash(wav),
                "reference": file_hash(ref),
                "renderer": metrics(wav, ref),
                "codec": metrics(ctrl, ref),
            }
        aggregate[group] = {}
        for arm in ("renderer", "codec"):
            stats = {}
            for m in (
                "duration_ratio",
                "f0_contour_correlation",
                "aligned_mel_db",
                "median_f0_error_semitones",
            ):
                values = [r[arm][m] for r in rows[group].values() if m in r[arm]]
                stats[m] = {
                    "n": len(values),
                    "median": median(values) if values else None,
                }
            aggregate[group][arm] = stats
    write_json(dest / "phrases.json", rows)
    write_json(
        ROOT / "results/joint-hours-voice.json",
        {
            "call_traces": manifests,
            "reference": file_hash(run / "prosody-references/manifest.json"),
            "renderer": file_hash(BASE / "voice.pt"),
            "reference_voice": refs["voice"],
            "phrases": file_hash(dest / "phrases.json"),
            "counts": counts,
            "matched_phrases": aggregate,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    audit(a.run, a.device)
