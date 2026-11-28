"""Check matched interventions, audible waveform preservation and whole-utterance prosody."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash

from .binding_human import books
from .corpus import ROOT, WORK, write_json
from .hours_data import HUMAN
from .listener_review import read
from .measure import prosody
from .scope_audit import digest_signal
from .teacher import VOICE, aligned_voice, phone_ids
from .telephone_eval import FRESH
from .telephone_replay import READER, joint
from .voice import read_pcm


def references(run, labels=None):
    import onnxruntime as ort

    dest = run / "prosody-references"
    dest.mkdir(exist_ok=True)
    path = dest / "manifest.json"
    lexicon = WORK / "speech-meridiem-v2/lexicon.json"
    if labels is None:
        count = sum(len(read(p)["rows"]) for p in (HUMAN, FRESH))
        labels = {next(books(i))[2]["text"] for i in range(count)}
    labels = sorted(set(labels))
    inputs = {
        str(p.name): file_hash(p)
        for p in (
            lexicon,
            WORK / "teacher/aligned.onnx",
            WORK / "teacher/voices-v1.0.bin",
        )
    }
    if path.exists():
        manifest = read(path)
        if (
            manifest["inputs"] != inputs
            or manifest["voice"] != VOICE
            or set(labels) != manifest["rows"].keys()
            or any(
                file_hash(dest / r["wav"]) != r["sha256"]
                for r in manifest["rows"].values()
            )
        ):
            raise ValueError("Changed whole-sentence references")
        return manifest
    ort.set_seed(7931)
    session, teacher = aligned_voice()
    style = teacher.get_voice_style(VOICE)
    vocabulary = read(lexicon)
    rows = {}
    for i, text in enumerate(labels):
        ids = phone_ids(text, vocabulary)
        signal, lengths = session.run(
            None,
            {
                "tokens": np.asarray([ids], dtype=np.int64),
                "style": style[len(ids) - 2],
                "speed": np.array([1.0], dtype=np.float32),
            },
        )
        if signal.size != int(lengths.sum()) * 600:
            raise ValueError("Truncated teacher output")
        wav = dest / f"{i:03d}.wav"
        pcm = np.rint(np.clip(signal.flatten(), -1, 1) * 32767).astype("<i2")
        write_wav(wav, np.pad(pcm, (0, 12000)))
        rows[text] = {"wav": wav.name, "sha256": file_hash(wav)}
    manifest = {"voice": VOICE, "language": "en-us", "inputs": inputs, "rows": rows}
    part = path.with_suffix(".partial")
    write_json(part, manifest)
    part.replace(path)
    return manifest


def audit(run):
    manifest = references(run)
    voice = read(ROOT / "results/voice-review-05.json")["parent_sha256"]
    by_label, comparisons, sequences = {}, {}, {}
    for panel, index in (("human", HUMAN), ("introduced", FRESH)):
        baseline = (
            READER.parents[1] / "telephone-withdrawals/factored"
            if panel == "human"
            else run / "spoken/original/scoped/introduced"
        )
        baseline_prov = read(baseline / "provenance.json")
        for arm in ("wording", "lexical"):
            dest = run / "spoken" / arm / "scoped" / panel
            weights = read(dest / "provenance.json")["weights"]
            if weights["voice"] != voice or any(
                weights[k] != baseline_prov["weights"][k]
                for k in ("voice", "reader", "retrieval")
            ):
                raise ValueError("Unmatched downstream components")
            counts, paired = Counter(), Counter()
            for r in read(index)["rows"]:
                original = read(baseline / (r["id"] + ".json"))
                candidate = read(dest / (r["id"] + ".json"))
                if len(original) != 4:
                    raise ValueError("Incomplete trial")
                left, right = [], []
                for a, b in zip(original, candidate, strict=True):
                    if any(a[k] != b[k] for k in ("gold", "edit", "input", "body")):
                        raise ValueError("Unpaired recording or edition")
                    for row, folder, keep in ((a, baseline, left), (b, dest, right)):
                        if file_hash(folder / row["wav"]) != row["sha256"]:
                            raise ValueError("Spoken output changed")
                        keep.append(joint(row["heard"], row["events"], row["gold"]))
                    events = [
                        [e for e in row["events"] if e["kind"] == "grounded"]
                        for row in (a, b)
                    ]
                    counts["trials"] += 1
                    if (
                        all(len(turns) == 1 for turns in events)
                        and events[0][0]["label"] == events[1][0]["label"]
                    ):
                        counts["same_single_plan"] += 1
                        counts["identical_active_pcm"] += digest_signal(
                            baseline / a["wav"]
                        ) == digest_signal(dest / b["wav"])
                    label = b["gold"]["text"]
                    if (
                        arm == "lexical"
                        and b["edit"] == "current"
                        and right[-1]["exact_spans"]
                        and len(events[1]) == 1
                        and events[1][0]["label"] == label
                        and label not in by_label
                    ):
                        ref = manifest["rows"][label]
                        by_label[label] = {
                            "output": b["sha256"],
                            "reference": ref["sha256"],
                            "heard": b["heard"],
                            "exact_sentence": right[-1]["exact_sentence"],
                            **prosody(
                                read_pcm(dest / b["wav"]),
                                read_pcm(run / "prosody-references" / ref["wav"]),
                            ),
                        }
                old, new = (all(i["joint"] for i in side) for side in (left, right))
                paired[
                    "both_passed"
                    if old and new
                    else "gained"
                    if new
                    else "lost"
                    if old
                    else "neither"
                ] += 1
            key = arm + "-" + panel
            comparisons[key] = dict(counts)
            sequences[key] = dict(paired)
    keys = (
        "duration_ratio",
        "f0_contour_correlation",
        "median_f0_error_semitones",
        "f0_range_ratio",
    )
    write_json(
        ROOT / "results/telephone-listener-audit.json",
        {
            "voice": voice,
            "references": file_hash(run / "prosody-references/manifest.json"),
            "matched_replay": comparisons,
            "paired_sequences": sequences,
            "prosody": {
                "distinct_supported_plans": len(by_label),
                "exact_transcripts": sum(
                    v["exact_sentence"] for v in by_label.values()
                ),
                "median": {
                    k: median(v[k] for v in by_label.values() if k in v)
                    for k in keys
                    if any(k in v for v in by_label.values())
                },
                "plans": by_label,
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--references-only", action="store_true")
    a = p.parse_args()
    (references if a.references_only else audit)(a.run)
