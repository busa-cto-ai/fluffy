"""Verify paired trial inputs, optimizer checkpoints and spoken waveform preservation."""

import argparse
import hashlib
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
import torch

from src.admission import file_hash

from .admission import verify_rows
from .corpus import ROOT, WORK, partition, write_json
from .governing_clock_words import normalize_clock
from .instruction_scope import PREVIOUS
from .listener_review import read
from .measure import prosody, tokens
from .operator_audit import audit_panel
from .scope_fit import SOURCE
from .voice import read_pcm
from .weekday_states import load


def digest_signal(wav):
    pcm = read_pcm(wav)
    active = np.flatnonzero(pcm)
    if not len(active):
        raise ValueError("Silent planned answer")
    return hashlib.sha256(pcm[active[0] : active[-1] + 1].tobytes()).hexdigest()


def wave_pairs(before, after):
    scores = Counter()
    examples = {}
    utterances = set()
    for p in sorted(before.glob("*.json")):
        if p.name == "provenance.json":
            continue
        for a, b in zip(read(p), read(after / p.name), strict=True):
            label = b["trace"].get("label")
            if label is None:
                continue
            utterances.add(label)
            scores["planned"] += 1
            same_words = tokens(normalize_clock(b["heard"])) == tokens(label)
            scores["complete_plan_transcribed"] += same_words
            if not same_words:
                examples.setdefault(label, b["heard"])
            if a["trace"].get("label") != label:
                continue
            scores["same_planned_words"] += 1
            scores["same_trimmed_pcm"] += digest_signal(
                before / a["wav"]
            ) == digest_signal(after / b["wav"])
    return {
        **scores,
        "distinct_plans": len(utterances),
        "clock_normalized_transcript_misses": examples,
    }


def voice_reference(run):
    folder = "speech-meridiem-v2"
    root = WORK / folder / "development"
    rows = read(root / "manifest.json")
    verify_rows("development", "target_voice", rows, speech_folder=folder)
    if {r["voice"] for r in rows} != {"af_heart"}:
        raise ValueError("Expected the single American-English reference voice")
    reference = {r["text"]: r for r in rows}
    distinct = {}
    # Each successfully grounded phrase contributes once, regardless of repeated recordings.
    for panel in ("field-speech", "spoken"):
        audio = run / panel / "copy"
        for path in sorted(audio.glob("*.json")):
            if path.name == "provenance.json":
                continue
            for t in read(path):
                gold, trace = t["gold"], t["trace"]
                text = trace.get("label")
                if text in distinct or text not in reference or not gold["span"]:
                    continue
                if (
                    text != gold["answer"]
                    or trace.get("evidence") != gold["span"]
                    or any(trace.get(k) != gold[k] for k in ("source", "version"))
                ):
                    continue
                row = reference[text]
                distinct[text] = {
                    "heard": t["heard"],
                    "exact_transcript": tokens(normalize_clock(t["heard"]))
                    == tokens(text),
                    "output": t["sha256"],
                    "reference": row["sha256"],
                    **prosody(read_pcm(audio / t["wav"]), read_pcm(root / row["wav"])),
                }
    keys = (
        "duration_ratio",
        "f0_contour_correlation",
        "f0_range_ratio",
        "median_f0_error_semitones",
    )
    return {
        "reference_voice": "af_heart",
        "available_reference_lines": len(reference),
        "matched_grounded_phrases": len(distinct),
        "exact_transcripts": sum(v["exact_transcript"] for v in distinct.values()),
        "median": {
            k: median([v[k] for v in distinct.values() if k in v])
            for k in keys
            if any(k in v for v in distinct.values())
        },
        "lines": distinct,
    }


def browser_revisions(run):
    compared = {}
    report = {}
    for arm in ("context", "copy", "copy-familiar"):
        root = run / "status-browser" / arm / "parent-grace2/duplex"
        summary = read(ROOT / f"results/field-authority-browser-{arm}.json")
        reader = "copy" if arm == "copy-familiar" else arm
        if summary["reader"] != file_hash(run / reader / "reader.pt"):
            raise ValueError("Browser report refers to a different reader")
        for voice, result in summary["cases"].items():
            (trial,) = read(root / voice / "panel.json")
            score = read(root / voice / "score.json")
            dates = (
                list(range(101, 105)) if arm == "copy-familiar" else list(range(1, 5))
            )
            trace = root / "traces" / result["session"]
            if (
                not score["identical_questions_captured"]
                or not score["changes_applied_before_questions"]
                or not all(
                    e["source"] == s
                    for e, s in zip(score["played"], trial["sources"], strict=True)
                )
                or result["source_versions"] != dates
                or trial["versions"] != dates
                or file_hash(trace / "playout.wav") != result["playout"]
                or file_hash(trace / "trace.json") != result["trace"]
            ):
                raise ValueError("Incorrect source revision, question or saved playout")
            identity = (
                trial["sources"],
                trial["expected"],
                trial["question_sha256"],
                trial["question_ranges"],
            )
            if compared.setdefault(voice, identity) != identity:
                raise ValueError(
                    "The matched browser trials differed in caller or target answers"
                )
        vals = list(summary["cases"].values())
        report[arm] = {
            "correct_turns": sum(sum(v["correct"]) for v in vals),
            "turns": sum(len(v["correct"]) for v in vals),
            "complete_sessions": sum(all(v["correct"]) for v in vals),
            "frames": sum(v["frames"] for v in vals),
            "continuous_sessions": sum(v["capture_contiguous"] for v in vals),
            "missing_mic_samples": sum(v["missing_mic_samples"] for v in vals),
            "playout_misses": sum(v["playout_misses"] for v in vals),
            "compute_over_80ms": sum(v["compute_over_80ms"] for v in vals),
        }
    return report


def audit(run):
    dependencies = {"evidence", "duplex_probe", "field_wording", "inheritance_live"}
    out = {
        "base_git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "torch": str(torch.__version__),
        "study_code_sha256": {
            p.name: file_hash(p)
            for p in sorted((ROOT / "code").glob("*.py"))
            if "scope" in p.stem or "authority" in p.stem or p.stem in dependencies
        },
    }
    grouped = [
        (
            "opposing",
            140,
            [
                run / "spoken" / a
                for a in ("original", "locator", "context", "support", "copy")
            ],
        ),
        (
            "field_changes",
            120,
            [
                run / "field-speech" / a
                for a in ("context", "support", "admission", "copy")
            ],
        ),
        (
            "single",
            240,
            [
                PREVIOUS / "spoken/enhanced",
                *[
                    run / "single/spoken" / ("scope-" + a)
                    for a in ("context", "support", "copy")
                ],
            ],
        ),
        (
            "human",
            144,
            [
                PREVIOUS / "human/operator-enhanced",
                *[
                    run / "human" / ("scope-" + a)
                    for a in ("context", "support", "copy")
                ],
            ],
        ),
    ]
    for name, n, dirs in grouped:
        out[name] = audit_panel(run, [d.resolve() for d in dirs], n)
        out[name]["waveform"] = wave_pairs(dirs[0], dirs[-1])
    out["checkpoints"] = {}
    for arm, path, prefix in (
        ("threshold", SOURCE, "operator.locate.bias"),
        ("locator", SOURCE, "operator.locate."),
        ("context", SOURCE, "operator.scope."),
        ("support", run / "context/reader.pt", "authority."),
        ("admission", run / "context/reader.pt", "ordinary."),
        ("copy", run / "context/reader.pt", "ordinary."),
    ):
        saved = load(run / arm / "last.pt")
        if saved["step"] != 6000 or not saved["optimizer"]["state"]:
            raise ValueError("Incomplete training")
        parent = load(path)["weights"]
        new = load(run / arm / "reader.pt")["weights"]
        altered = {
            k
            for k, v in new.items()
            if k not in parent or not torch.equal(v, parent[k])
        }
        if (
            not altered
            or set(parent) - set(new)
            or any(not k.startswith(prefix) for k in altered)
        ):
            raise ValueError("Unintended parameter update")
        out["checkpoints"][arm] = {
            "step": saved["step"],
            "changed_parameters": sum(new[k].numel() for k in altered),
            "sha256": file_hash(run / arm / "reader.pt"),
        }
    groups = {}
    for name in ("scope", "authority"):
        bodies = []
        for part, split in (("fit", "train"), ("confirmation", "development")):
            r = load(run / (("" if name == "scope" else "authority-") + part + ".pt"))[
                "rows"
            ]
            for row in r:
                spans = [row["gold"]] if name == "scope" else row["spans"]
                if any(partition(s["value"]) != split for s in spans if s):
                    raise ValueError("Factual value crossed a split")
            bodies.append({row["body"] for row in r})
        if bodies[0] & bodies[1]:
            raise ValueError("Handbook crossed a split")
        groups[name] = [len(s) for s in bodies]
    out["distinct_fit_and_confirmation_passages"] = groups
    out["voice_reference"] = voice_reference(run)
    out["four_turn_browser_sessions"] = browser_revisions(run)
    write_json(ROOT / "results/instruction-scope-audit.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    audit(p.parse_args().run)
