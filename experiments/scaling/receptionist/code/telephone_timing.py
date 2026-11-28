"""Distinguish a grounded answer from one triggered only after the caller finishes the request."""

import argparse
from collections import Counter
from pathlib import Path

from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

from src.admission import file_hash
from src.codec import FRAME, RATE

from .corpus import ROOT, WORK, write_json
from .hours_data import HUMAN
from .listener_review import read
from .measure import tokens
from .telephone_eval import FRESH
from .telephone_replay import joint

PANELS = {"human": HUMAN, "introduced": FRESH}


def time_words(run, device):
    model_dir = WORK.parent / "whisper-small.en"
    model = WhisperForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, attn_implementation="eager"
    )
    proc = WhisperProcessor.from_pretrained(model_dir, local_files_only=True)
    asr = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=proc.tokenizer,
        feature_extractor=proc.feature_extractor,
        device=device,
    )
    bounds = {}
    for manifest in PANELS.values():
        for row in read(manifest)["rows"]:
            path = WORK / "human-fields/clips" / (row["id"] + ".wav")
            if file_hash(path) != row["wav_sha256"]:
                raise ValueError("Unexpected input waveform")
            result = asr(
                str(path),
                return_timestamps="word",
                generate_kwargs={
                    "num_beams": 1,
                    "do_sample": False,
                    "max_new_tokens": 64,
                },
            )
            spans = [
                w["timestamp"]
                for w in result["chunks"]
                if tokens(w["text"]) == ["hours"]
            ]
            bounds[row["id"]] = {
                "input": row["wav_sha256"],
                "hours": spans[-1] if spans and None not in spans[-1] else None,
            }
    write_json(
        run / "hours-word-times.json",
        {
            "inputs": {p: file_hash(f) for p, f in PANELS.items()},
            "asr": file_hash(model_dir / "model.safetensors"),
            "rows": bounds,
        },
    )


def audit(run):
    source = run / "hours-word-times.json"
    times = read(source)
    if times["inputs"] != {p: file_hash(f) for p, f in PANELS.items()}:
        raise ValueError("Caller panel changed")
    results, examples = {}, {}
    for panel, manifest in PANELS.items():
        for arm, mode in (
            ("original", "scoped"),
            ("wording", "scoped"),
            ("lexical", "scoped"),
            ("wording", "native"),
            ("lexical", "native"),
        ):
            dest = run / "spoken" / arm / mode / panel
            counts = Counter()
            for r in read(manifest)["rows"]:
                bounds = times["rows"][r["id"]]
                if bounds["input"] != r["wav_sha256"]:
                    raise ValueError("Mismatched word timing")
                word = bounds["hours"]
                end = (160 + r["start_ms"] + r["duration_ms"] - r["crop_ms"][0]) / 1000
                trials = read(dest / (r["id"] + ".json"))
                if len(trials) != 4:
                    raise ValueError("Incomplete sequence")
                # The source crop ends here. Whisper often extends a final word into
                # the appended half-second of silence, so use its onset only.
                last_source_sample = (160 + r["crop_ms"][1] - r["crop_ms"][0]) / 1000
                heard_onset = word is not None and 0 <= word[0] < min(
                    word[1], last_source_sample
                )
                grounded, one, timely, after_onset = [], [], [], []
                for t in trials:
                    lookups = [
                        (e["tick"] + 1) * FRAME / RATE
                        for e in t["events"]
                        if e["kind"] == "lookup"
                    ]
                    grounded.append(joint(t["heard"], t["events"], t["gold"])["joint"])
                    one.append(len(lookups) == 1)
                    timely.append(one[-1] and lookups[0] >= end)
                    after_onset.append(
                        one[-1] and heard_onset and lookups[0] >= word[0]
                    )
                    if (
                        arm == "lexical"
                        and mode == "scoped"
                        and t["edit"] == "current"
                        and grounded[-1]
                        and one[-1]
                        and lookups[0] < end
                    ):
                        examples[r["id"]] = {
                            "input": r["wav_sha256"],
                            "call_end_s": end,
                            "lookup_s": lookups[0],
                            "hours_s": word,
                        }
                passed = all(grounded)
                counts.update(
                    requests=1,
                    asr_located_hours_onset=heard_onset,
                    asr_end_in_trailing_padding=word is not None
                    and word[1] > last_source_sample,
                    joint=passed,
                    joint_one_lookup=passed and all(one),
                    joint_after_annotated_end=passed and all(timely),
                    joint_with_one_lookup_after_asr_hours_onset=passed
                    and all(after_onset),
                    primary=int(r.get("primary", True)),
                    primary_joint_after_annotated_end=r.get("primary", True)
                    and passed
                    and all(timely),
                )
            results[f"{arm}-{mode}-{panel}"] = dict(counts)
    write_json(
        ROOT / "results/telephone-listener-timing.json",
        {
            "word_timing": file_hash(source),
            "counts": results,
            "early_positive_examples": examples,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("action", choices=("bounds", "audit"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.action == "bounds":
        time_words(a.run, a.device)
    else:
        audit(a.run)
