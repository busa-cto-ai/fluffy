"""Evaluate the fixed acoustic training endpoint on phrases and actual handbook calls."""

import argparse
import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.admission import file_hash

from .acoustic_code_review import (
    PITCH,
    VOICE,
    blind_comparison,
    confirmation_spectra,
    render_voice_interventions,
    replay_selected_voice,
)
from .carrier_data import PAIRED
from .carrier_review import render
from .clause_data import FOLDER
from .corpus import ROOT, write_json
from .depth_review import FACT_REFS, score_revision_values
from .listener_review import read
from .long_voice import evaluate
from .measure import abstains
from .paired_review import score_calibration
from .phrase_exposure import FIT
from .pitch_session import pitch_score
from .voice_phrase_coverage import scripts
from .voice_phrase_review import SPLIT, score_render
from .voiced_transitions import compare as voiced_transitions


def calibration_curve(run, device):
    receipt = read(run / "training/fit.json")
    expected = read(PAIRED)["checkpoints"]
    with (
        (run / "calibration.lock").open("a") as lock,
        (run / "calibration.log").open("a") as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = [
            score_calibration(run, step, device, log)
            for step in expected
            if step <= receipt["completed_steps"]
        ]
        write_json(run / "coverage-calibration.json", result)
        return result


def evaluate_endpoint(run, device):
    spec = read(FIT)
    step = spec["step"]
    control_run = Path(spec["control_run"])
    base = read(ROOT / "results/voice-phrase-coverage-baseline.json")
    prev = read(control_run / "training/fit.json")
    receipt = read(run / "training/fit.json")
    settings = receipt["settings"]
    if (
        receipt["completed_steps"] != step
        or prev["completed_steps"] != step
        or settings["protocol"] != file_hash(PAIRED)
        or settings["phrase_coverage"]["protocol"] != file_hash(FIT)
    ):
        raise ValueError("Exposure comparison requires completed matched training runs")
    for k in (
        "parent",
        "codec",
        "contrast_trace",
        "banks",
        "manifests",
        "qualified_by_sign",
        "train_rooms",
        "train_nonzero_minute_times",
        "objectives",
    ):
        if settings[k] != prev["settings"][k]:
            raise ValueError(f"Unmatched training input: {k}")
    original = control_run / "training" / f"voice-step-{step:06d}.pt"
    if base["weights"]["paired_endpoint"] != file_hash(original):
        raise ValueError("Different paired training comparator")
    weight = run / "training" / f"voice-step-{step:06d}.pt"
    h = file_hash(weight)
    phrases = scripts()[SPLIT]

    def words():
        with (run / "endpoint.log").open("a") as log:
            render(
                run / "expanded",
                weight,
                "phrase-coverage",
                run / "active",
                device,
                log,
                timing=True,
            )
            facts = evaluate(run, step, FACT_REFS, device, log, FOLDER)
            pitch = pitch_score(
                run / "development-pitch",
                weight,
                "development",
                VOICE / "pitch-confirmations/report.json",
                device,
                log,
            )["metrics"]
        return (
            score_render(run / "expanded", weight, phrases, run / "active"),
            facts,
            pitch,
        )

    def recordings():
        with (run / "interventions.log").open("a") as log:
            render_voice_interventions(run, step, h, device, log)

    with ThreadPoolExecutor(max_workers=2) as pool:
        replay_job = pool.submit(recordings)
        scores, facts, pitch = words()
        curve = calibration_curve(run, device)
        replay_job.result()
    with (run / "interventions.log").open("a") as log:
        replay = replay_selected_voice(run, step, h, device, log)
    numbers = score_revision_values(
        {"candidate_05": Path("runs/receptionist-candidate-05"), "expanded": run},
        "expanded",
        replay,
    )
    texture = confirmation_spectra(
        run, read(PITCH / "report.json"), read(run / "development-pitch/report.json")
    )
    onsets = voiced_transitions(
        run / "active", {k: run / k for k in ("active", "paired_endpoint", "expanded")}
    )
    gen = scores["candidate"]["all"]
    reference = base["scores"]["paired"]["candidate"]["all"]
    gates = {
        "familiar": facts["exact"] >= 49,
        "abstains": abstains(facts["abstention_transcript"]),
        "pitch": pitch["correct_direction"] >= 6
        and pitch["qualified"] == pitch["measurable"] == 12,
        "sentences": gen["exact_sentences"] >= reference["exact_sentences"],
        "values": gen["exact_values"] >= reference["exact_values"],
        "paired_call_values": numbers["expanded"]["both_values_correct"]
        >= numbers["candidate_05"]["both_values_correct"],
        "empty": replay["challenger"]["scores"]["empty"]["spoken_correct"]
        == replay["parent_scores"]["empty"]["spoken_correct"]
        == 90,
    }
    if all(gates.values()):
        probes = []
        panels = {
            k: {r["text"]: r for r in read(run / k / "report.json")["rows"]}
            for k in ("active", "expanded")
        }
        for field in ("opening", "room", "closing"):
            texts = sorted(t for t, d in phrases.items() if d["field"] == field)
            text = texts[len(texts) // 2]
            clips = []
            for arm, panel in panels.items():
                row = panel[text]
                clips.append(
                    (
                        run / arm,
                        {
                            "wav": "candidate-" + row["wav"],
                            "sha256": row["modes"]["candidate"]["sha256"],
                        },
                    )
                )
            probes.append((text, *clips))
        blind_comparison(run, probes, base["weights"]["active"], h, seed=h)
    write_json(
        ROOT / "results/voice-phrase-fit-development.json",
        {
            "protocol": file_hash(FIT),
            "weight": h,
            "baseline_report": file_hash(
                ROOT / "results/voice-phrase-coverage-baseline.json"
            ),
            "training": receipt,
            "calibration": curve,
            "transfer": scores,
            "canonical": facts,
            "pitch": pitch,
            "confirmation_spectrum": texture,
            "reference_timed_voicing": onsets,
            "ordinary": replay,
            "numeric": numbers,
            "listening_criteria": gates,
            "blind_key_sha256": file_hash(run / "listen-key.json")
            if all(gates.values())
            else None,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--curve", action="store_true")
    a = p.parse_args()
    if a.curve:
        calibration_curve(a.run, a.device)
    else:
        with (a.run / "endpoint.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            evaluate_endpoint(a.run, a.device)
