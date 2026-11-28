"""Audit a listener change against matched development recordings and actual browser playout."""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.admission import file_hash
from src.model_store import MODELS, verify_release

from .bundle import COMPONENTS
from .corpus import DAYS, FIELDS, ROOT, SERVICES, WORK, questions, write_json
from .fit_turn_listener import selection


def read(path):
    return json.loads(path.read_text())


def locate_spoken_errors(rows, factual):
    """Count the first observed discrepancy on each missed current or revised utterance."""
    by_id = {r["id"]: r for r in questions("development")}
    outcomes = Counter()
    missed_plans = {}
    for (question, condition), row in rows.items():
        if condition not in ("current", "revision"):
            continue
        gold = by_id[question]
        result = row["result"]
        slots = {
            "site": SERVICES[gold["site"]],
            "day": DAYS[gold["day"]],
            "field": FIELDS[gold["field"]],
        }
        if row["spoken_correct"]:
            stage = "spoken_correct"
        elif any(result.get(name) != value for name, value in slots.items()):
            stage = "acoustic_request"
        elif not row["source_correct"]:
            stage = "source_or_version"
        elif not row["span_correct"]:
            stage = "evidence_span"
        elif not row["content_correct"]:
            stage = "planned_utterance"
        else:
            stage = "transcript_differs_from_correct_plan"
            text = row["expected_utterance"]
            if text not in missed_plans:
                missed_plans[text] = {
                    "isolated_transcripts": {
                        mode: item["transcript"] for mode, item in factual[text].items()
                    },
                    "replay_transcripts": Counter(),
                }
            missed_plans[text]["replay_transcripts"][row["transcript"]] += 1
        outcomes[stage] += 1
    return {
        "first_discrepancy": outcomes,
        "correct_plans_with_transcript_errors": missed_plans,
    }


def matched_replay(
    baseline,
    candidate,
    panel,
    weights,
    parent,
    *,
    voice_only=False,
    isolated_folder=None,
):
    keys = ("input_sha256", "expected", "expected_utterance")
    metrics = ("source_correct", "span_correct", "spoken_correct")
    tables = []
    for directory, expected in ((baseline, parent["weights"]), (candidate, weights)):
        folder = directory / panel
        report = read(folder / "report.json")
        lines = (folder / "traces.jsonl").read_text().splitlines()
        rows = {(r["question"], r["condition"]): r for r in map(json.loads, lines)}
        count = 630 if panel == "interventions" else 90
        if (
            report["weights"] != expected
            or (report["split"], report["recordings"], report["trials"])
            != ("development", 90, count)
            or len(rows) != len(lines)
            or len(rows) != count
            or len({key[0] for key in rows}) != 90
            or report["reader_query"] != parent["reader_query"]
            or report["speech_folder"] != parent["speech_folder"]
        ):
            raise ValueError(f"Mismatched {panel} replay in {folder}")
        tables.append(rows)
    original, adapted = tables
    if original.keys() != adapted.keys():
        raise ValueError("Question and condition assignments changed")
    changes = {metric: Counter() for metric in metrics}
    for key, row in adapted.items():
        old = original[key]
        if any(row[k] != old[k] for k in keys):
            raise ValueError(f"Stimulus or ground truth differs at {key}")
        if voice_only:
            fields = (
                "query",
                "candidates",
                "site",
                "day",
                "field",
                "source",
                "version",
                "evidence",
                "label",
            )
            if any(row["result"].get(k) != old["result"].get(k) for k in fields):
                raise ValueError(
                    f"Changing the renderer altered an upstream decision at {key}"
                )
        for metric in metrics:
            delta = int(row[metric]) - int(old[metric])
            changes[metric][{1: "gained", -1: "lost", 0: "unchanged"}[delta]] += 1
    summary = {
        "scores": report["scores"],
        "matched_trials": len(adapted),
        "changes": changes,
    }
    if panel == "interventions":
        if isolated_folder is None:
            isolated_folder = (candidate if voice_only else baseline) / "dev-facts"
        isolated = read(isolated_folder / "report.json")
        if (
            isolated["voice_sha256"] != weights["voice"]
            or isolated["split"] != "development"
        ):
            raise ValueError(
                "Isolated voice controls must match the development bundle"
            )
        factual = {r["text"]: r["conditions"] for r in isolated["phrases"]}
        summary["current_and_revision_utterances"] = locate_spoken_errors(
            adapted, factual
        )
    return summary


def review(candidate, baseline, fit_dir):
    recipe_path = MODELS / (candidate.name + ".json")
    recipe = read(recipe_path)
    verify_release(candidate.name, MODELS / "weights" / candidate.name)
    weights = {name: recipe["files"][name + ".pt"]["sha256"] for name in COMPONENTS}
    parent = read(ROOT / "results/candidate-development.json")
    parent_recipe = read(MODELS / (parent["id"] + ".json"))
    if any(
        recipe[k] != parent_recipe[k]
        for k in ("language", "assistant_voice", "reader_query", "acoustic_corpus")
    ) or {
        name
        for name in recipe["files"].keys() | parent_recipe["files"].keys()
        if recipe["files"].get(name) != parent_recipe["files"].get(name)
    } != {"listener.pt"}:
        raise ValueError("Expected identical codec, text assets and inference settings")
    changed = {name for name in weights if weights[name] != parent["weights"][name]}
    if baseline.name != parent["id"] or changed != {"listener"}:
        raise ValueError(
            "Expected a listener-only comparison against the frozen baseline"
        )
    fit = read(fit_dir / "fit.json")
    if (
        fit["provenance"]["parent"] != parent["weights"]["listener"]
        or file_hash(fit_dir / "listener.pt") != weights["listener"]
    ):
        raise ValueError("Listener training does not match the candidate bundle")
    sweeps = read(fit_dir / "phase.json")
    sweep_scores = {
        r["listener_sha256"]: r["correct"] for r in sweeps["listeners"].values()
    }
    if sweeps["fixture_sha256"] != file_hash(
        candidate / "interruption/office-correction.wav"
    ):
        raise ValueError(
            "Different correction recording in alignment sweep and browser"
        )
    admissions = {}
    for split, hash_group in (
        ("train", "second_train"),
        ("train-extra", "second_train"),
        ("development", "second_dev"),
    ):
        info = read(WORK / "callers" / split / "second-turn.json")
        if info["sha256"] != fit["provenance"][hash_group][split]:
            raise ValueError("Second-turn feature bank changed")
        admissions[split] = {
            "source_recordings": info["distinct_questions"],
            "admitted_variants": info["included"],
            "excluded_variants": len(info["excluded"]),
        }
    paced = {
        name: read(candidate / name / "score.json")
        for name in ("revisions", "interruption")
    }
    for name, trial in paced.items():
        if (
            trial["browser"]["grounding_checkpoints"] != weights
            or trial["browser"]["captured_question_sha256"]
            != parent["paced"][name]["browser"]["captured_question_sha256"]
        ):
            raise ValueError(
                "Browser replay used different weights or microphone samples"
            )
    panels = {
        name: matched_replay(baseline, candidate, name, weights, parent)
        for name in ("interventions", "weekdays")
    }
    scorecard = {
        "id": candidate.name,
        "split": "development",
        "manifest": str(recipe_path.relative_to(MODELS.parent)),
        "manifest_sha256": file_hash(recipe_path),
        "weights": weights,
        "parent_scorecard_sha256": file_hash(
            ROOT / "results/candidate-development.json"
        ),
        "raw_reports": {
            path.resolve().relative_to(MODELS.parent).as_posix(): file_hash(path)
            for path in (
                fit_dir / "fit.json",
                fit_dir / "phase.json",
                candidate / "weekdays/report.json",
                candidate / "interventions/report.json",
                candidate / "interruption/score.json",
                candidate / "revisions/score.json",
            )
        },
        "voice_development": {
            k: parent[k]
            for k in (
                "factual_utterances",
                "pause_pairs",
                "terminal_intonation",
                "blind_audio",
                "blind_key_sha256",
            )
        },
        "voice_score_source": "candidate-development.json (identical renderer and codec SHA-256)",
        "listener_training": {
            "admission": admissions,
            "curve": fit["history"],
            "selection": "Maximize 3 * canonical + second_turn, then all_three. Earliest checkpoint wins ties.",
            "selected": max(fit["history"], key=selection),
            "provenance": fit["provenance"],
        },
        "correction_offsets": {
            "trials": sweeps["trials"],
            "distinct_corrections": sweeps["distinct_corrections"],
            "fixture_sha256": sweeps["fixture_sha256"],
            "parent_correct": sweep_scores[parent["weights"]["listener"]],
            "adapted_correct": sweep_scores[weights["listener"]],
            "offset_samples": sweeps["offsets_samples"],
        },
        "panels": panels,
        "paced": paced,
        "human_voice_verdict": parent["human_voice_verdict"],
        "final_evaluation": "sealed",
        "scope": "90 recordings of one synthetic development caller. The seven interventions and weekday questions reuse these recordings. Browser input is prerecorded English speech on a real playout clock.",
    }
    write_json(MODELS.parent / recipe["scorecard"], scorecard)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("fit_dir", type=Path)
    a = p.parse_args()
    review(a.candidate, a.baseline, a.fit_dir)
