"""Verify a selected reader on fresh passages and matched microphone-to-speech trials."""

import argparse
import fcntl
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.admission import file_hash
from src.evidence import asset_dir
from src.model_store import verify_release

from .corpus import DAYS, FIELDS, ROOT, WORK, questions, schedule, write_json
from .evidence import SpanPolicy
from .listener_review import read
from .long_voice import command
from .passage_context import status_pair
from .reader_rehearsal import REHEARSAL
from .reasoning_data import BASE, DESIGN
from .voice import CODEC
from .voice_text import UNKNOWN


def revision_pairs(rows):
    pairs = defaultdict(list)
    for r in rows:
        if r["family"] == "revision":
            pairs[r["episode"], r["day"], r["field"]].append(r)
    counts = defaultdict(Counter)
    for pair in pairs.values():
        if {r["revision"] for r in pair} != {0, 1} or len(pair) != 2:
            raise ValueError("Expected both status revisions for each question")
        a, b = pair
        if (a["expected_span"] is None) != (b["expected_span"] is None):
            raise ValueError("Revision pair changed whether the requested value exists")
        kind = "missing" if a["expected_span"] is None else "supported"
        correct = sum(r["selected_span"] == r["expected_span"] for r in pair)
        counts[kind]["pairs"] += 1
        counts[kind][("neither", "one", "both")[correct]] += 1
    return counts


@torch.inference_mode()
def fresh(trace, cache, design, weights, device):
    bank = torch.load(cache, map_location="cpu", weights_only=True)
    if (
        bank["provenance"]["design"] != file_hash(design)
        or bank["provenance"]["part"] != cache.stem
    ):
        raise ValueError("Unexpected fresh development set")
    choices = {}
    totals = {}
    for name, path in weights.items():
        model = (
            SpanPolicy.from_bundle(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            .to(device)
            .eval()
        )
        counts = defaultdict(Counter)
        rows = []
        for item in bank["rows"]:
            state = model.publish(
                item["x"].float().to(device)[None], item["g"].to(device)[None]
            )
            for n, (sentence, left, right) in enumerate(item["labels"].tolist()):
                day, field = divmod(n, len(FIELDS))
                found = model.extract(
                    state,
                    torch.eye(len(DAYS), device=device)[None, day : day + 1],
                    torch.eye(len(FIELDS), device=device)[None, field : field + 1],
                    item["body"],
                    item["offsets"],
                )
                expected = (
                    None
                    if sentence < 0
                    else [item["offsets"][left][0], item["offsets"][right][1]]
                )
                selected = found["span"] if found is not None else None
                kind = "missing" if expected is None else "supported"
                for group in ("all", item["family"]):
                    counts[group][kind] += 1
                    counts[group][kind + "_correct"] += selected == expected
                rows.append(
                    {
                        "episode": item["episode"],
                        "revision": item["revision"],
                        "family": item["family"],
                        "day": day,
                        "field": field,
                        "expected_span": expected,
                        "selected_span": selected,
                    }
                )
        choices[name] = rows
        totals[name] = counts
    write_json(trace, choices)
    return {
        "episodes": len({r["episode"] for r in bank["rows"]}),
        "passages": len(bank["rows"]),
        "bank_sha256": file_hash(cache),
        "trace_sha256": file_hash(trace),
        "scores": totals,
        "revision_pairs": {
            name: revision_pairs(rows) for name, rows in choices.items()
        },
    }


def plan_outcome(row, question):
    if row["content_correct"]:
        return "correct plan"
    result, expected = row["result"], row["expected"]
    if not row["source_correct"]:
        return "different source or revision"
    span = result["evidence"]
    if span is None:
        return "reader returned null"
    if result["label"] == UNKNOWN:
        return "selected text could not be spoken as the requested field"
    ep = int(expected["scope"].rsplit("-", 1)[1])
    body, keys = schedule("development", ep, 1, question["site"])
    arms = list(
        status_pair(
            "development",
            ep,
            body,
            keys,
            markers=expected["markers"],
            suffix=expected["position"] == "suffix",
        )
    )
    text, gold, obsolete = arms[expected["version"] - 301]
    a, b = span["span"]
    if (
        text[a:b] != span["value"]
        or gold[question["day"], question["field"]] != expected["evidence"]
    ):
        raise ValueError(
            "Selected span or gold refers to a different sentence-status trial"
        )
    if any(lo <= a < b <= hi for lo, hi in obsolete):
        return "obsolete sentence"
    matches = [
        (d, f) for (d, f), v in gold.items() if v and list(v["span"]) == span["span"]
    ]
    if any(f == question["field"] for _, f in matches):
        return "requested field for a different day"
    if any(d == question["day"] for d, _ in matches):
        return "different field for the requested day"
    return "other incorrect span"


def microphone(run, panel, reader, device, log, *, previous=None, previous_reader=None):
    previous = previous or (
        Path("runs/receptionist-answerability-01/microphone")
        if panel == "answerability"
        else Path("runs/receptionist-candidate-05") / panel
    )
    old = read(previous / "report.json")
    weights = {k: BASE / (k + ".pt") for k in old["weights"]}
    if previous_reader is not None:
        weights["reader"] = previous_reader
    if {k: file_hash(v) for k, v in weights.items()} != old["weights"]:
        raise ValueError("Unexpected microphone comparator")
    weights["reader"] = reader
    dest = run / panel
    if not dest.exists():
        with TemporaryDirectory(dir=run, prefix=panel + "-") as tmp:
            staged = Path(tmp) / "audio"
            args = [
                staged,
                "--panel",
                panel,
                "--reader-query",
                old["reader_query"],
                "--speech-folder",
                old["speech_folder"],
                "--device",
                device,
                "--recordings",
                90,
            ]
            for k, v in weights.items():
                args.extend(["--" + k, v])
            command("evaluate", args, log)
            staged.rename(dest)
    report = read(dest / "report.json")
    if report["weights"] != {k: file_hash(v) for k, v in weights.items()} or any(
        old[k] != report[k]
        for k in (
            "panel",
            "split",
            "trials",
            "recordings",
            "reader_query",
            "speech_folder",
        )
    ):
        raise ValueError("Replay model or trial set changed")

    def traces(root):
        rows = list(map(json.loads, (root / "traces.jsonl").read_text().splitlines()))
        index = {(r["question"], r["condition"]): r for r in rows}
        if len(index) != len(rows) or len(rows) != report["trials"]:
            raise ValueError("Incomplete replay")
        return index

    before, after = traces(previous), traces(dest)
    if before.keys() != after.keys():
        raise ValueError("Different microphone cases")
    changes = defaultdict(Counter)
    paired = defaultdict(lambda: defaultdict(list))
    outcomes = defaultdict(lambda: defaultdict(Counter))
    scripts = {q["id"]: q for q in questions("development")}
    for key, row in after.items():
        prior = before[key]
        if any(
            row[k] != prior[k]
            for k in ("input_sha256", "expected", "expected_utterance")
        ) or any(
            row["result"].get(k) != prior["result"].get(k)
            for k in (
                "site",
                "day",
                "field",
                "query",
                "candidates",
                "source",
                "version",
            )
        ):
            raise ValueError(
                f"Acoustic input, retrieval or expected answer changed at {key}"
            )
        for folder, r in ((previous, prior), (dest, row)):
            if file_hash(folder / r["wav"]) != r["sha256"]:
                raise ValueError("Output audio fingerprint mismatch")
        for metric in ("span_correct", "content_correct", "spoken_correct"):
            delta = int(row[metric]) - int(prior[metric])
            changes[metric][{0: "unchanged", 1: "gained", -1: "lost"}[delta]] += 1
        if panel in (
            "answerability",
            "wording-transfer",
            "interleaved-rules",
            "wording-scale",
        ):
            kind = "supported" if row["expected"]["evidence"] else "missing"
            for label, r in (("parent", prior), ("challenger", row)):
                paired[kind, label][row["question"]].append(r["spoken_correct"])
                if panel == "answerability":
                    outcomes[label][kind][plan_outcome(r, scripts[r["question"]])] += 1
    both = {}
    for (kind, label), by_question in paired.items():
        if any(len(v) != 2 for v in by_question.values()):
            raise ValueError("Each question requires both handbook revisions")
        both.setdefault(kind, {})[label] = sum(all(v) for v in by_question.values())
    return {
        "recordings": report["recordings"],
        "trials": report["trials"],
        "parent": old["scores"],
        "challenger": report["scores"],
        "matched_changes": changes,
        "correctly_spoken_both_revisions": both,
        **({"plan_outcomes": outcomes} if outcomes else {}),
        "trace_sha256": file_hash(dest / "traces.jsonl"),
    }


def review(run, device, log, first_run=None):
    selection = read(run / "training/selection.json")
    reader = Path(selection["path"])
    if file_hash(reader) != selection["sha256"]:
        raise ValueError("Selected checkpoint changed")
    verify_release(BASE.name, BASE)
    manifest = read(BASE.parents[1] / (BASE.name + ".json"))
    for name, info in manifest["files"].items():
        path = BASE / name
        if name.startswith("bert/"):
            path = asset_dir() / path.name
        elif name.startswith("modernbert/"):
            path = WORK / "modernbert-base" / path.name
        elif name == "mimi.safetensors":
            path = CODEC
        if file_hash(path) != info["sha256"]:
            raise ValueError(f"Effective inference asset differs for {name}")
    weights = {"parent": BASE / "reader.pt", "challenger": reader}
    parent, child = [
        torch.load(v, map_location="cpu", weights_only=True)["weights"]
        for v in weights.values()
    ]
    if any(not torch.equal(child[k], v) for k, v in parent.items()):
        raise ValueError("Original reader weights changed")
    training = read(run / "training/fit.json")
    if bool(first_run) != ("rehearsal_design" in training["provenance"]):
        raise ValueError("The supplied run must match the checkpoint's training method")
    if first_run and training["provenance"]["rehearsal_design"] != file_hash(REHEARSAL):
        raise ValueError("Rehearsal protocol changed")
    bank_scores = fresh(
        run / "fresh-decisions.json",
        (first_run or run) / "banks/fresh_development.pt",
        DESIGN,
        weights,
        device,
    )
    write_json(run / "fresh-summary.json", bank_scores)
    extra = {}
    if first_run:
        earlier = read(first_run / "training/selection.json")
        previous_weight = Path(earlier["path"])
        if (
            file_hash(previous_weight) != earlier["sha256"]
            or earlier["sha256"]
            != read(ROOT / "results/reasoning-reader-development.json")["reader_sha256"]
        ):
            raise ValueError(
                "Confirmation requires the first study's selected checkpoint"
            )
        extra["confirmation"] = fresh(
            run / "confirmation-decisions.json",
            run / "rehearsal-banks/confirmation.pt",
            REHEARSAL,
            {**weights, "first_fit": previous_weight},
            device,
        )
        write_json(run / "confirmation-summary.json", extra["confirmation"])
    reports = {
        panel: microphone(run, panel, reader, device, log)
        for panel in ("answerability", "weekdays")
    }
    write_json(
        ROOT
        / "results"
        / (
            "reader-rehearsal-development.json"
            if first_run
            else "reasoning-reader-development.json"
        ),
        {
            "split": "development",
            "parent": BASE.name,
            "reader_sha256": file_hash(reader),
            "selection": selection,
            "training": training,
            **extra,
            "fresh": bank_scores,
            "microphone": reports,
            "scope": "Fresh passage scores use the intended day and field. The two offline microphone panels use recorded English requests and the actual audio from candidate 05's fixed voice, transcribed with Whisper. No final-split evaluation or live listener rating.",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--first-run", type=Path)
    p.add_argument(
        "--handbook-controls",
        action="store_true",
        help="Run the 630 standard retrieval, empty-corpus and revision controls for the reviewed rehearsal fit",
    )
    args = p.parse_args()
    with (
        (args.run / "review.lock").open("a") as lock,
        (args.run / "review.log").open("a", buffering=1) as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.handbook_controls:
            card = read(ROOT / "results/reader-rehearsal-development.json")
            reader = Path(card["selection"]["path"])
            if (
                reader.parent.parent.resolve() != args.run.resolve()
                or file_hash(reader) != card["reader_sha256"]
            ):
                raise ValueError(
                    "Handbook controls require the reviewed rehearsal checkpoint"
                )
            report = microphone(args.run, "interventions", reader, args.device, log)
            write_json(
                ROOT / "results/reader-rehearsal-handbooks.json",
                {
                    "split": "development",
                    "reader_sha256": file_hash(reader),
                    "study_sha256": file_hash(
                        ROOT / "results/reader-rehearsal-development.json"
                    ),
                    "scope": "The same 90 recorded English requests under seven corpus conditions. Each arm uses its own real generated audio and Whisper transcript.",
                    **report,
                },
            )
        else:
            review(args.run, args.device, log, args.first_run)
