"""Compare question word order and separate factual content from acoustic rendering."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from src.admission import file_hash

from .carrier_errors import value_words
from .corpus import DAYS, ROOT, write_json
from .weekday_replay import ARMS
from .weekday_speakers import scripts


def records(run, arm, part):
    prompts = {q["id"]: q for q in scripts(part)}
    folder = run / arm / ("weekday-speakers" if part == "fresh" else "weekday-fronted")
    rows = {}
    for r in map(json.loads, (folder / "traces.jsonl").read_text().splitlines()):
        q = prompts[r["question"]]
        k = (q["speaker"], q["site"], q["field"], q["day"], r["condition"])
        if k in rows:
            raise ValueError("Duplicate recorded request")
        rows[k] = r
    return rows


def answer_voice(run):
    rows = records(run, "parent", "fresh")
    by_phrase = defaultdict(list)
    errors = Counter()
    for (*_, condition), r in rows.items():
        if condition == "empty" or not r["content_correct"]:
            continue
        by_phrase[r["expected_utterance"]].append(r)
        if not r["spoken_correct"]:
            errors[r["transcript"]] += 1
    metrics = defaultdict(list)
    for group in by_phrase.values():
        for key in (
            "duration_ratio",
            "f0_contour_correlation",
            "median_f0_error_semitones",
        ):
            values = [r["prosody"][key] for r in group if key in r.get("prosody", {})]
            if values:
                metrics[key].append(median(values))
    reference_dir = Path("runs/receptionist-candidate-03/dev-facts")
    reference_path = reference_dir / "report.json"
    isolated = json.loads(reference_path.read_text())
    live = json.loads((run / "parent/weekday-speakers/report.json").read_text())
    if isolated["voice_sha256"] != live["weights"]["voice"]:
        raise ValueError("The reference panel used a different renderer")
    comparison = {}
    for line in isolated["phrases"]:
        text = line["text"]
        missed = [r for r in by_phrase.get(text, []) if not r["spoken_correct"]]
        if not missed:
            continue
        modes = line["conditions"]
        for item in modes.values():
            if file_hash(reference_dir / item["wav"]) != item["sha256"]:
                raise ValueError("Isolated voice waveform changed")
        comparison[text] = {
            **{k: item["transcript"] for k, item in modes.items()},
            "replay": dict(Counter(r["transcript"] for r in missed)),
        }
    return {
        "reference_panel": file_hash(reference_path),
        "isolated_controls_for_misses": comparison,
        "trace": file_hash(run / "parent/weekday-speakers/traces.jsonl"),
        "correct_plans": sum(map(len, by_phrase.values())),
        "distinct_correctly_planned_replies": len(by_phrase),
        "median_over_distinct_replies": {
            k: {"median": median(v), "distinct": len(v)} for k, v in metrics.items()
        },
        "incorrect_full_transcripts": dict(errors),
    }


def compare(run):
    base = {}
    results = {}
    for arm in ARMS:
        late, early = [records(run, arm, p) for p in ("fresh", "fronted")]
        outcomes = defaultdict(Counter)
        for key, left in late.items():
            right = early[key]
            voice, _, _, day, condition = key
            if (
                left["expected"] != right["expected"]
                or left["expected_utterance"] != right["expected_utterance"]
            ):
                raise ValueError("A wording pair changed the assigned handbook")
            if condition == "empty":
                continue
            for style, r in (("weekday_last", left), ("weekday_first", right)):
                ok = r["result"].get("day") == DAYS[day]
                if arm == "parent":
                    base[key, style] = (
                        ok,
                        r["spoken_correct"],
                        r["result"].get("label"),
                        r["scored_pcm_sha256"],
                    )
                prior, spoken, label, scored_pcm = base[key, style]
                for group in ("all", voice):
                    stats = outcomes[group, style]
                    if condition == "original":
                        stats["weekday_gained_vs_parent"] += ok and not prior
                        stats["weekday_lost_vs_parent"] += prior and not ok
                        stats["weekday_correct"] += ok
                    same_label = r["result"].get("label") == label
                    stats["same_planned_reply"] += same_label
                    stats["same_scored_pcm_and_plan"] += (
                        same_label and r["scored_pcm_sha256"] == scored_pcm
                    )
                    stats["spoken_gained_vs_parent"] += (
                        r["spoken_correct"] and not spoken
                    )
                    stats["spoken_lost_vs_parent"] += spoken and not r["spoken_correct"]
                    stats["correct_day_and_source"] += ok and r["source_correct"]
                    stats["incorrect_plan_with_correct_day_and_source"] += (
                        ok and r["source_correct"] and not r["content_correct"]
                    )
                    stats["correct_plan_mistranscribed"] += (
                        r["content_correct"] and not r["spoken_correct"]
                    )
                    stats["mistranscribed_with_correct_value"] += (
                        r["content_correct"]
                        and not r["spoken_correct"]
                        and value_words(r["transcript"])
                        == value_words(r["expected_utterance"])
                    )
                    stats["incorrect_day_but_correct_spoken"] += (
                        not ok and r["spoken_correct"]
                    )
        results[arm] = {
            group: {
                style: dict(outcomes[group, style])
                for style in ("weekday_first", "weekday_last")
            }
            for group in sorted({k[0] for k in outcomes})
        }
    write_json(
        ROOT / "results/weekday-speakers-outcomes.json",
        {"arms": results, "voice": answer_voice(run)},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    compare(parser.parse_args().run)
