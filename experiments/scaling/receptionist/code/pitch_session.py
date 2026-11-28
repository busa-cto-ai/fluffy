"""Train and assess the matched-intonation challenger without changing the active release."""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from src.admission import file_hash

from .clause_data import FOLDER
from .corpus import ROOT, write_json
from .long_voice import clause_evaluation, command, evaluate
from .measure import abstains
from .pitch_review import PROTOCOL, listening_panel, select

STEPS = (3000, 6000, 9000)


def read(path):
    return json.loads(path.read_text())


def pitch_score(folder, weight, panel, controls, device, log):
    if not (folder / "report.json").is_file():
        with TemporaryDirectory(prefix=".evaluation-", dir=folder.parent) as tmp:
            staged = Path(tmp) / "audio"
            command(
                "pitch_review",
                ["score", staged, weight, panel, controls, "--device", device],
                log,
            )
            staged.rename(folder)
    data = read(folder / "report.json")
    if (data["panel"], data["voice_sha256"], data["controls_sha256"]) != (
        panel,
        file_hash(weight),
        file_hash(controls),
    ):
        raise ValueError(f"Incompatible evaluation in {folder}")
    return data


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    training = out / "training"
    cal = args.pitch_controls / "calibration-intonation-contrasts.json"
    development = args.prior_voice / "pitch-confirmations/report.json"
    with (
        (out / "session.lock").open("a") as lock,
        (out / "assessment.log").open("a", buffering=1) as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for step in STEPS:
            snapshot = training / f"voice-step-{step:06d}.pt"
            last = training / "last.pt"
            state = (
                torch.load(last, map_location="cpu", weights_only=True)
                if last.exists()
                else None
            )
            completed = 0 if state is None else state["step"]
            if state is not None and (
                state["settings"]["protocol_sha256"] != file_hash(PROTOCOL)
                or state["settings"]["parent_sha256"] != file_hash(args.parent)
            ):
                raise ValueError("Different pitch fit or parent")
            del state
            if completed < step:
                if args.reviews_only:
                    raise ValueError(f"Training has not committed step {step}")
                command(
                    "refine_voice",
                    [
                        args.parent,
                        training,
                        "--steps",
                        STEPS[-1],
                        "--through",
                        step,
                        "--resume",
                        "--distill",
                        "--clauses",
                        "--speech-folder",
                        FOLDER,
                        "--intonation-controls",
                        args.pitch_controls / "train-intonation-contrasts.json",
                        "--device",
                        args.device,
                    ],
                    log,
                )
            pitch_score(
                out / f"calibration-{step:06d}",
                snapshot,
                "calibration",
                cal,
                args.device,
                log,
            )
        pitch_score(
            out / "calibration-parent",
            args.parent,
            "calibration",
            cal,
            args.device,
            log,
        )
        select(out, args.parent)
        selection = read(out / "selection.json")
        weight = Path(selection["challenger"])
        step = selection["selected_for_transfer"]
        parent = pitch_score(
            out / "development-parent",
            args.parent,
            "development",
            development,
            args.device,
            log,
        )
        child = pitch_score(
            out / "development-challenger",
            weight,
            "development",
            development,
            args.device,
            log,
        )
        if (
            parent["controls_sha256"] != child["controls_sha256"]
            or parent["manifest_sha256"] != child["manifest_sha256"]
        ):
            raise ValueError("Mismatched development pitch panel")
        listening_panel(out, parent, child)
        ref = out / "reference-audio"
        if not (ref / "report.json").is_file():
            with TemporaryDirectory(prefix=".reference-", dir=out) as tmp:
                staged = Path(tmp) / "audio"
                command(
                    "pitch_controls",
                    [staged, cal, development, "--device", args.device],
                    log,
                )
                staged.rename(ref)
        reference = read(ref / "report.json")
        for panel, path in (
            ("development", out / "development-parent"),
            ("calibration", out / "calibration-parent"),
        ):
            rendered = read(path / "report.json")
            control = reference["panels"][panel]
            if (
                reference["codec_sha256"],
                control["manifest_sha256"],
                control["utterances"],
                control["transcripts_sha256"],
            ) != (
                rendered["codec_sha256"],
                rendered["manifest_sha256"],
                rendered["metrics"]["utterances"],
                file_hash(ref / f"{panel}-transcripts.json"),
            ):
                raise ValueError(f"Reference and renderer controls disagree on {panel}")
        facts = evaluate(out, step, args.factual_controls, args.device, log, FOLDER)
        base_facts = read(args.prior_voice / "dev-facts/comparison.json")["runs"][
            "candidate"
        ]
        prev_clause = read(args.prior_clauses / "clauses-009000/report.json")
        if {prev_clause["voice_sha256"], base_facts["voice_sha256"]} != {
            file_hash(args.parent)
        }:
            raise ValueError("Different renderer in regression controls")
        clauses = clause_evaluation(
            out / "clause-transfer",
            weight,
            args.device,
            log,
            args.prior_clauses / "clauses-parent",
        )
        baseline = prev_clause["scores"]["candidate"]
        a, b = parent["metrics"], child["metrics"]
        gates = {
            "calibration_pass": selection["calibration_pass"],
            "development_directions": b["measurable"] == a["qualified"]
            and b["correct_direction"] > a["correct_direction"],
            "development_contrast_error": b["median_absolute_error_semitones"]
            < a["median_absolute_error_semitones"],
            "development_intelligibility": b["word_errors"] <= a["word_errors"],
            "factual_content": facts["exact"] >= base_facts["exact"],
            "spoken_abstention": abstains(facts["abstention_transcript"]),
            "clauses": clauses["wer"] <= baseline["wer"],
        }
        trace = read(training / "fit.json")
        report = {
            "protocol_sha256": file_hash(PROTOCOL),
            "parent_sha256": file_hash(args.parent),
            "challenger_sha256": file_hash(weight),
            "selected_step": step,
            "training": trace,
            "calibration_parent": selection["parent"],
            "curve": selection["curve"],
            "eligible_steps": selection["eligible_steps"],
            "development": {"parent": a, "challenger": b},
            "reference_transcription": reference,
            "fact_controls": {
                "parent_exact": base_facts["exact"],
                "parent_wer": base_facts["wer"],
                "challenger": facts,
            },
            "clauses": {"parent": baseline, "challenger": clauses},
            "gates": gates,
            "passed_objective_criteria": all(gates.values()),
            "changed_tensors": selection["changed_tensors"],
            "reports_sha256": {
                str(p): file_hash(p)
                for p in [
                    out / "selection.json",
                    out / "development-parent/report.json",
                    out / "development-challenger/report.json",
                    out / "listen-key.json",
                    ref / "report.json",
                    out / "clause-transfer/report.json",
                    out / f"dev-{step:06d}/report.json",
                ]
            },
            "scope": "One synthetic English reference voice. The calibration and development panels have 64 word sequences each, with recurring prefixes and endings. Direction is scored only on contrasts preserved by both the reference and Mimi. Whisper scores the actual generated waveforms. Human quality and final test are separate assessments.",
        }
        write_json(ROOT / "results/intonation-fit-development.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--parent",
        type=Path,
        default=Path("models/weights/receptionist-candidate-05/voice.pt"),
    )
    p.add_argument(
        "--pitch-controls",
        type=Path,
        default=Path("runs/receptionist-intonation-data-01"),
    )
    p.add_argument(
        "--prior-voice", type=Path, default=Path("runs/receptionist-candidate-03")
    )
    p.add_argument(
        "--prior-clauses", type=Path, default=Path("runs/receptionist-voice-clauses-01")
    )
    p.add_argument(
        "--factual-controls",
        type=Path,
        default=Path("runs/receptionist-voice-dev-meridiem-parent"),
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--reviews-only", action="store_true")
    run(p.parse_args())
