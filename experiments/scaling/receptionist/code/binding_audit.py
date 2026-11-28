"""Verify what was trained and pair the measured utterances across reader interventions."""

import argparse
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

from src.admission import file_hash

from .admission import verify_rows
from .binding_callers import SPLIT
from .binding_review import reader_path
from .corpus import ROOT, WORK, partition, write_json
from .field_binding_data import CONFIG, PRIOR
from .governing_clock_words import normalize_clock
from .listener_review import read
from .measure import prosody, tokens
from .scope_audit import digest_signal
from .voice import read_pcm
from .weekday_states import load


def passage_splits(run):
    design = read(CONFIG)
    report, train_combinations, held_facts = {}, set(), {}
    fit_bodies = set()
    for name in ("train", "seen", "crossed", "novel"):
        path = run / ("authority-fit.pt" if name == "train" else name + ".pt")
        rows = load(path)["rows"]
        bodies = {r["body"] for r in rows}
        values = {s["value"] for r in rows for s in r["spans"] if s is not None}
        split = "train" if name == "train" else "development"
        if any(partition(v) != split for v in values) or bodies & fit_bodies:
            raise ValueError("Handbook or value crossed split")
        pairs = {tuple(pair) for r in rows for pair in r.get("combinations", [])}
        if name == "train":
            fit_bodies, train_combinations = bodies, pairs
        elif name == "crossed" and pairs & train_combinations:
            raise ValueError(
                "Reserved status-field pair appeared in the expanded training set"
            )
        elif name == "seen" and not pairs <= train_combinations:
            raise ValueError("Unseen pair entered the familiar-pair panel")
        if name != "train":
            for r in rows:
                identity = (r["values"], r["order"], r["current"], r["day"], r["field"])
                if (
                    held_facts.setdefault((r["episode"], r["edit"]), identity)
                    != identity
                ):
                    raise ValueError("Matched wording panels contain different facts")
        report[name] = {
            "rows": len(rows),
            "distinct_bodies": len(bodies),
            "observed_pairs": len(pairs),
            "bank": file_hash(path),
        }
    for key in ("status", "fields"):
        old = {s for group in design[key] for s in group}
        new = {s for group in design["novel_" + key] for s in group}
        if old & new:
            raise ValueError(
                "Identical expressions in the new-wording and training banks"
            )
    return report


def training(run):
    result = {}
    for arm in ("admission", "copy", "factored"):
        ck = load(run / arm / "last.pt")
        path = reader_path(run, arm)
        before = load(run / ("copy" if arm == "factored" else "context") / "reader.pt")[
            "weights"
        ]
        after = load(path)["weights"]
        changed = {
            k for k, v in after.items() if k not in before or not v.equal(before[k])
        }
        prefix = "binding." if arm == "factored" else "ordinary."
        if (
            ck["step"] != 6000
            or not ck["optimizer"]["state"]
            or not changed
            or before.keys() - after.keys()
            or any(not k.startswith(prefix) for k in changed)
            or any(not after[prefix + k].equal(v) for k, v in ck["policy"].items())
        ):
            raise ValueError("Inconsistent training export")
        result[arm] = {
            "step": ck["step"],
            "sha256": file_hash(path),
            "updated_parameters": sum(after[k].numel() for k in changed),
            "provenance": ck["provenance"],
        }
    return result


def recordings(run, panel, arms, reference):
    root = run / panel
    guide = root / arms[0]
    sums = {arm: Counter() for arm in arms[1:]}
    lines = {}
    for p in sorted(guide.glob("*.json")):
        if p.name == "provenance.json":
            continue
        histories = [read(root / a / p.name) for a in arms]
        for results in zip(*histories, strict=True):
            base = results[0]
            paths = []
            answers = []
            for t, arm in zip(results, arms, strict=True):
                path = root / arm / t["wav"]
                if file_hash(path) != t["sha256"] or any(
                    t[k] != base[k] for k in ("input", "edit", "body", "gold")
                ):
                    raise ValueError("Mismatched recording, source or gold")
                paths.append(path)
                answers.append(t.get("events", t.get("trace")))
            for j, arm in enumerate(arms[1:], 1):
                c = sums[arm]
                c["compared_editions"] += 1
                if len(answers[j]) != len(answers[0]):
                    raise ValueError("Reader changed the number of utterances")
                for old, current in zip(answers[0], answers[j], strict=True):
                    if any(
                        old.get(k) != current.get(k)
                        for k in (
                            "query",
                            "candidates",
                            "source",
                            "version",
                            "address",
                            "section",
                            "site",
                            "day",
                            "field",
                        )
                    ):
                        raise ValueError("Upstream query, request or source changed")
                if (
                    len(answers[j]) == 1
                    and answers[0][0]["label"] == answers[j][0]["label"]
                ):
                    c["same_plan"] += 1
                    c["same_trimmed_pcm"] += digest_signal(paths[0]) == digest_signal(
                        paths[j]
                    )
            if panel == "new-callers":
                t = results[-1]
                gold = t["gold"]
                if len(answers[-1]) != 1 or not gold["span"]:
                    continue
                ev = answers[-1][0]
                text = ev.get("label")
                if (
                    text not in reference
                    or text in lines
                    or text != gold["answer"]
                    or ev.get("evidence") != gold["span"]
                    or any(ev.get(k) != gold[k] for k in ("source", "version"))
                ):
                    continue
                row, ref = reference[text]
                lines[text] = {
                    "heard": t["heard"],
                    "exact": tokens(normalize_clock(t["heard"])) == tokens(text),
                    "audio": str(paths[-1]),
                    "sha256": t["sha256"],
                    "reference": row["sha256"],
                    **prosody(read_pcm(paths[-1]), read_pcm(ref)),
                }
    return {"paired": sums, "grounded_phrases": lines}


def clocks(run):
    samples = {}
    summary = {}
    for label, root, score in (
        (
            "baseline-original",
            PRIOR / "status-browser/copy",
            "field-authority-browser-copy",
        ),
        ("copy-original", run / "browser/copy", "field-binding-browser-copy"),
        (
            "factored-original",
            run / "browser/factored",
            "field-binding-browser-factored",
        ),
        (
            "copy-crossed",
            run / "crossed-browser/copy",
            "field-binding-crossed-browser-copy",
        ),
        (
            "factored-crossed",
            run / "crossed-browser/factored",
            "field-binding-crossed-browser-factored",
        ),
    ):
        root = root / "parent-grace2/duplex"
        result = read(ROOT / f"results/{score}.json")
        arm = label.split("-")[0]
        if file_hash(reader_path(run, arm)) != result["reader"]:
            raise ValueError("Incorrect live reader")
        vals = list(result["cases"].values())
        if set(result["cases"]) != {"af_aoede", "am_eric"}:
            raise ValueError("Missing browser speaker")
        for voice, v in result["cases"].items():
            (panel,) = read(root / voice / "panel.json")
            scored = read(root / voice / "score.json")
            versions = (
                list(range(201, 205)) if "crossed" in label else list(range(1, 5))
            )
            trace = root / "traces" / v["session"]
            identity = [
                panel[k]
                for k in ("question_sha256", "question_ranges", "sources", "expected")
            ]
            if (
                not scored["identical_questions_captured"]
                or not scored["changes_applied_before_questions"]
                or samples.setdefault(voice, identity) != identity
                or [e["source"] for e in scored["played"]] != panel["sources"]
                or v["source_versions"] != versions
                or panel["versions"] != versions
                or file_hash(trace / "playout.wav") != v["playout"]
                or file_hash(trace / "trace.json") != v["trace"]
            ):
                raise ValueError(
                    "Changed browser capture, timing, source, target or playout"
                )
        summary[label] = {
            "turns": sum(len(v["correct"]) for v in vals),
            "correct": sum(sum(v["correct"]) for v in vals),
            "complete_sessions": sum(all(v["correct"]) for v in vals),
            "frames": sum(v["frames"] for v in vals),
            "continuous": sum(v["capture_contiguous"] for v in vals),
            "missing_mic_samples": sum(v["missing_mic_samples"] for v in vals),
            "playout_misses": sum(v["playout_misses"] for v in vals),
            "compute_over_80ms": sum(v["compute_over_80ms"] for v in vals),
        }
    return summary


def audit(run):
    folder = "speech-meridiem-v2"
    root = WORK / folder / "development"
    refs = read(root / "manifest.json")
    verify_rows("development", "target_voice", refs, speech_folder=folder)
    if {r["voice"] for r in refs} != {"af_heart"}:
        raise ValueError("Unexpected reference speaker")
    refs = {r["text"]: (r, root / r["wav"]) for r in refs}
    verify_rows(SPLIT, "input", read(WORK / "callers" / SPLIT / "manifest.json"))
    study = {
        "base_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "code": {
            p.name: file_hash(p)
            for p in (ROOT / "code").glob("*.py")
            if "binding" in p.stem or p.stem in ("authority_span_fit", "evidence")
        },
        "training": training(run),
        "passages": passage_splits(run),
    }
    for panel, arms in (
        ("new-callers", ("baseline", "copy", "factored")),
        ("telephone-withdrawals", ("baseline", "factored")),
    ):
        study[panel] = recordings(run, panel, arms, refs)
    lines = study["new-callers"]["grounded_phrases"]
    study["voice"] = {
        "reference": "af_heart",
        "matched_distinct_phrases": len(lines),
        "exact_transcripts": sum(x["exact"] for x in lines.values()),
        "medians": {
            k: median(x[k] for x in lines.values() if k in x)
            for k in ("duration_ratio", "f0_contour_correlation", "f0_range_ratio")
            if any(k in x for x in lines.values())
        },
    }
    study["browser"] = clocks(run)
    write_json(ROOT / "results/field-binding-audit.json", study)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    audit(p.parse_args().run)
