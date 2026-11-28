"""Factor recorded request interpretation and sentence status on matched handbook revisions."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import DAYS, FIELDS, ROOT, SERVICES, write_json
from .passage_context import answerability_cases
from .voice_text import UNKNOWN, reply


def analyze(run, out):
    prior = json.loads((ROOT / "results/answerability-development.json").read_text())
    mic = run / "microphone/traces.jsonl"
    crossed = run / "crossed-traces.json"
    if (file_hash(mic), file_hash(crossed)) != (
        prior["microphone"]["waveform_trace_sha256"],
        prior["decision_trace"],
    ):
        raise ValueError("Expected the reviewed microphone and sentence-status traces")
    current = Path("models/weights/receptionist-candidate-05/reader.pt")
    original = Path("models/weights/receptionist-candidate-03/reader.pt")
    readers = json.loads((run / "crossed.json").read_text())["readers"]
    weights = []
    for name, path in ((str(current), current), ("gold sentence status", original)):
        if readers[name]["sha256"] != file_hash(path):
            raise ValueError(f"Unexpected reader weights for {name}")
        weights.append(
            torch.load(path, map_location="cpu", weights_only=True)["weights"]
        )
    learned, base = weights
    if set(learned) - set(base) != {"superseded.weight", "superseded.bias"} or any(
        not torch.equal(learned[k], v) for k, v in base.items()
    ):
        raise ValueError("The two readers must share all span-selection weights")
    bank = {
        (
            r["reader"],
            r["episode"],
            tuple(r["markers"]),
            r["position"],
            r["day"],
            r["field"],
        ): r["selections"]
        for r in json.loads(crossed.read_text())
    }
    trials = list(map(json.loads, mic.read_text().splitlines()))
    cases = {
        (q["id"], arm): (q, pack, gold)
        for q, arm, pack, gold in answerability_cases("development")
    }
    if (
        len(cases) != 72
        or {(r["question"], r["condition"]) for r in trials} != cases.keys()
        or len(trials) != len(cases)
    ):
        raise ValueError("Expected both revisions for the registered 36 recordings")
    counts = defaultdict(lambda: defaultdict(Counter))
    remaining_errors = defaultdict(Counter)
    rows = []
    for row in trials:
        q, pack, gold = cases[row["question"], row["condition"]]
        actual = row["result"]
        if row["expected"] != gold or (
            actual["source"],
            actual["version"],
            actual["site"],
        ) != (gold["source"], gold["version"], SERVICES[q["site"]]):
            raise ValueError(
                "Stored observation differs from its registered passage or site"
            )
        if file_hash(mic.parent / row["wav"]) != row["sha256"]:
            raise ValueError("Changed microphone replay waveform")
        text = pack.docs[gold["source"]]["sections"]["entry"]
        lookup = (
            int(pack.scope.rsplit("-", 1)[1]),
            tuple(gold["markers"]),
            gold["position"],
        )
        side = gold["version"] - 301
        observed = DAYS.index(actual["day"]), FIELDS.index(actual["field"])
        intended = q["day"], q["field"]
        kind = "supported" if gold["evidence"] else "missing"
        plans = {}
        for inputs, (day, field) in (("microphone", observed), ("annotated", intended)):
            for status, reader in (
                ("learned", str(current)),
                ("annotated", "gold sentence status"),
            ):
                selection = bank[reader, *lookup, day, field][side]
                span = selection["extracted"]
                if span and text[slice(*span["span"])] != span["value"]:
                    raise ValueError(
                        "Extracted span does not belong to the recorded source revision"
                    )
                target = gold["evidence"]
                expected = (
                    {"value": target["value"], "span": list(target["span"])}
                    if target
                    else None
                )
                if inputs == "annotated" and selection["gold"] != expected:
                    raise ValueError(
                        "Counterfactual reference differs from the microphone question"
                    )
                plan = reply(field, span["value"] if span else None)
                if (inputs, status) == ("microphone", "learned") and (
                    span != actual["evidence"] or plan != actual["label"]
                ):
                    raise ValueError(
                        "Decision lookup failed to reproduce the recorded model output"
                    )
                arm = f"{inputs}_slots_{status}_status"
                plans[arm] = plan
                stats = counts[arm][kind]
                stats["trials"] += 1
                stats["correct_plan"] += plan == row["expected_utterance"]
                stats["abstention"] += plan == UNKNOWN
                stats["incorrect_factual_plan"] += plan not in (
                    UNKNOWN,
                    row["expected_utterance"],
                )
        oracle = "gold sentence status"
        selected = bank[oracle, *lookup, *intended][side]["extracted"]
        error = None
        if plans["annotated_slots_annotated_status"] != row["expected_utterance"]:
            matches = [
                (d, f)
                for d in range(len(DAYS))
                for f in range(len(FIELDS))
                if selected is not None
                and bank[oracle, *lookup, d, f][side]["gold"] == selected
            ]
            if any(f == q["field"] for _, f in matches):
                error = "requested field on a different day"
            elif any(d == q["day"] for d, _ in matches):
                error = "different field on the requested day"
            elif matches:
                error = "different field and day"
            else:
                error = "no applicable value matched the selected span"
            remaining_errors[kind][error] += 1
        rows.append(
            {
                "question": q["id"],
                "condition": row["condition"],
                "slots_correct": observed == intended,
                "expected": row["expected_utterance"],
                "plans": plans,
                "error_with_annotated_inputs": error,
                "recorded_transcript": row["transcript"],
            }
        )
    write_json(
        out,
        {
            "split": "development",
            "recordings": len({r["question"] for r in rows}),
            "trials": len(rows),
            "correct_microphone_day_and_field": sum(r["slots_correct"] for r in rows),
            "microphone_trace_sha256": file_hash(mic),
            "crossed_trace_sha256": file_hash(crossed),
            "reader_sha256": file_hash(current),
            "scores": counts,
            "errors_with_annotated_inputs": remaining_errors,
            "scope": "Each counterfactual holds the retrieved source and revision fixed. Annotated slots supply the intended day and field. Annotated sentence status masks only superseded sentences, leaving the reader to choose its span or null. Alternative arms score response plans. The recorded transcript comes from candidate 05's original microphone replay.",
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    analyze(args.run, args.out)
