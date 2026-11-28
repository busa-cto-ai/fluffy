"""Run resumable voice fits with held-out audio evaluation between training sessions."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from src.admission import file_hash

from .admission import SPEECH_FOLDERS
from .corpus import write_json
from .voice_text import UNKNOWN

MILESTONES = (2000, 5000, 10000, 15000, 20000, 25000, 30000, 35000, 40000)
PACKAGE = "experiments.scaling.receptionist.code."


def command(name, args, log):
    subprocess.run(
        [sys.executable, "-m", PACKAGE + name, *map(str, args)],
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )


def evaluate(run, step, controls, device, log, speech_folder="speech"):
    # Build each review in a fresh directory, publishing only complete output.
    target = run / f"dev-{step:06}"
    weight = run / "training" / f"voice-step-{step:06}.pt"
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix="review-", dir=run) as tmp:
            staged = Path(tmp) / "audio"
            command(
                "listening",
                [
                    staged,
                    "--voice",
                    weight,
                    "--controls-from",
                    controls,
                    "--speech-folder",
                    speech_folder,
                    "--all",
                    "--device",
                    device,
                ],
                log,
            )
            command(
                "voice_report",
                [staged / "comparison.json", "--run", "candidate", staged],
                log,
            )
            staged.rename(target)
    details = json.loads((target / "report.json").read_text())
    reference = json.loads((controls / "report.json").read_text())
    score = json.loads((target / "comparison.json").read_text())["runs"]["candidate"]
    if (
        details["voice_sha256"] != file_hash(weight)
        or details["reference_manifest"] != reference["reference_manifest"]
        or details["codec_sha256"] != reference["codec_sha256"]
        or details["split"] != "development"
        or score["held_out_phrases"] != 51
    ):
        raise ValueError("Wrong voice checkpoint or incomplete development evaluation")
    # Summarize pitch over factual phrases only, just like the WER and spectral distance.
    from statistics import median

    pitch = median(
        r["conditions"]["generated"]["prosody"]["f0_contour_correlation"]
        for r in details["phrases"]
        if r["text"] != UNKNOWN
        and "f0_contour_correlation" in r["conditions"]["generated"]["prosody"]
    )
    return {
        "step": step,
        "voice_sha256": details["voice_sha256"],
        "exact": score["exact"],
        "total": score["held_out_phrases"],
        "wer": score["wer"],
        "median_aligned_mel_db": score["median_aligned_mel_db"],
        "median_f0_contour_correlation": pitch,
        "abstention_transcript": score["abstention_transcript"],
    }


def plateau(curve):
    last = curve[-3:]

    def spread(key):
        values = [r[key] for r in last]
        return max(values) - min(values)

    return (
        len(last) == 3
        and spread("median_aligned_mel_db") <= 0.08
        and spread("exact") <= 2
        and spread("median_f0_contour_correlation") <= 0.08
        and all(r["abstention_passed"] for r in last)
    )


def clause_evaluation(out, voice, device, log, controls=None):
    if not out.exists():
        with tempfile.TemporaryDirectory(prefix="clauses-", dir=out.parent) as tmp:
            staged = Path(tmp) / "audio"
            args = [staged, "--voice", voice, "--device", device]
            if controls:
                args.extend(("--controls", controls))
            command("clause_review", args, log)
            staged.rename(out)
    result = json.loads((out / "report.json").read_text())
    if (
        result["voice_sha256"] != file_hash(voice)
        or result["split"] != "calibration-clauses"
        or result["utterances"] != 60
    ):
        raise ValueError("Incomplete calibration replay or wrong renderer")
    return result["scores"]["candidate"]


def run(out, parent, controls, device, speech_folder="speech", *, clauses=False):
    from .measure import abstains

    out.mkdir(parents=True, exist_ok=True)
    training = out / "training"
    milestones = (3000, 6000, 9000, 12000) if clauses else MILESTONES
    with (
        (out / "session.lock").open("a") as lock,
        (out / "training.log").open("a", buffering=1) as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if clauses:
            baseline = clause_evaluation(out / "clauses-parent", parent, device, log)
        curve = []
        for step in milestones:
            snapshot = training / f"voice-step-{step:06}.pt"
            state_path = training / "last.pt"
            # If a process stopped between publishing a milestone and committing
            # its optimizer, replay from the last consistent optimizer snapshot.
            import torch

            completed = 0
            if state_path.exists():
                state = torch.load(state_path, map_location="cpu", weights_only=True)
                if (
                    state["settings"]["parent_sha256"] != file_hash(parent)
                    or state["settings"]["steps"] != milestones[-1]
                    or state["settings"].get("clauses", False) != clauses
                ):
                    raise ValueError("Different parent checkpoint")
                completed = state["step"]
                del state
            if completed < step:
                args = [
                    parent,
                    training,
                    "--device",
                    device,
                    "--distill",
                    "--steps",
                    milestones[-1],
                    "--through",
                    step,
                    "--speech-folder",
                    speech_folder,
                ]
                if clauses:
                    args.append("--clauses")
                if training.exists():
                    args.append("--resume")
                command("refine_voice", args, log)
            if not snapshot.is_file():
                raise ValueError(f"Missing completed milestone {step}")
            result = evaluate(out, step, controls, device, log, speech_folder)
            result["abstention_passed"] = abstains(result["abstention_transcript"])
            if clauses:
                result["clauses"] = clause_evaluation(
                    out / f"clauses-{step:06}",
                    snapshot,
                    device,
                    log,
                    out / "clauses-parent",
                )
            curve.append(result)
            flat = step >= 20000 and plateau(curve)
            status = (
                "development_plateau"
                if flat
                else "budget_reached"
                if step == milestones[-1]
                else "training"
            )
            temporary = out / "progress.tmp.json"
            write_json(
                temporary,
                {
                    "status": status,
                    "minimum_steps": milestones[-1] if clauses else 20000,
                    "maximum_steps": milestones[-1],
                    **({"clause_parent": baseline} if clauses else {}),
                    "curve": curve,
                },
            )
            os.replace(temporary, out / "progress.json")
            if flat:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--controls", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--speech-folder", choices=SPEECH_FOLDERS, default="speech")
    parser.add_argument(
        "--clauses",
        action="store_true",
        help="Run the 12,000-update calibration-tracked acoustic refinement",
    )
    a = parser.parse_args()
    if a.clauses and a.speech_folder != "speech-meridiem-v2":
        parser.error("--clauses requires --speech-folder speech-meridiem-v2")
    run(a.out, a.parent, a.controls, a.device, a.speech_folder, clauses=a.clauses)
