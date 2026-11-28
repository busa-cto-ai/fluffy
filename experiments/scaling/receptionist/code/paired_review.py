"""Select on calibration, then verify words, pitch and factual speech on development."""

import argparse
import fcntl
from pathlib import Path

from src.admission import file_hash

from .acoustic_code_review import (
    BASE,
    PITCH,
    VOICE,
    blind_comparison,
    confirmation_spectra,
    replay_selected_voice,
)
from .carrier_data import PAIRED, TRANSFER, inventories
from .carrier_review import SHORT, render, summary
from .clause_data import FOLDER
from .corpus import ROOT, write_json
from .listener_review import read
from .long_voice import evaluate
from .measure import abstains
from .paired_voice import CONTROLS
from .pitch_session import pitch_score
from .short_fact_voice import scripts

OLD = Path("runs/receptionist-carrier-voice-01")
RESULT = ROOT / "results/paired-carrier-development.json"


def score_calibration(run, step, device, log):
    cfg = read(PAIRED)
    if step and step not in cfg["checkpoints"]:
        raise ValueError("Unregistered checkpoint")
    w = run / "training" / f"voice-step-{step:06d}.pt" if step else Path(cfg["parent"])
    short = run / f"short-{step:06d}" if step else OLD / "short-009000"
    control = SHORT / "parent"
    if step:
        render(short, w, "short-facts", control, device, log)
    factual = summary(short, w, scripts(), "calibration-short-facts", controls=control)
    pitch = pitch_score(
        run / (f"pitch-{step:06d}" if step else "calibration-parent"),
        w,
        "calibration",
        CONTROLS / "calibration-intonation-contrasts.json",
        device,
        log,
    )
    return {
        "step": step,
        "weight": file_hash(w),
        "factual": factual["fields"]["candidate"]["all"],
        "word_error_rate": factual["scores"]["candidate"]["wer"],
        "pitch": pitch["metrics"],
        "factual_report": factual["report_sha256"],
        "pitch_controls": pitch["controls_sha256"],
    }


def select(curve, baseline):
    for r in curve:
        pitch = r["pitch"]
        r["criteria"] = [
            r["factual"]["exact"] >= 38,
            r["factual"]["numeric_exact"] >= 47,
            pitch["measurable"] == pitch["qualified"] == 16,
            pitch["correct_direction"] >= baseline["pitch"]["correct_direction"],
        ]

    def rank(r):
        return (
            -sum(r["criteria"]),
            -r["pitch"]["correct_direction"],
            r["pitch"]["median_absolute_error_semitones"],
            r["word_error_rate"],
            r["step"],
        )

    return min(curve, key=rank)


def listen(run, fresh, old, new, weights):
    # Select the median sorted sentence of each field, independently of transcripts.
    probes = []
    for field in ("opening", "room", "closing"):
        lines = sorted(t for t, info in fresh.items() if info[0] == field)
        text = lines[len(lines) // 2]
        locations = []
        for folder, report in (
            (run / "transfer-candidate05", old),
            (run / "transfer-selected", new),
        ):
            row = next(r for r in report["rows"] if r["text"] == text)
            locations.append(
                (
                    folder,
                    {
                        "wav": "candidate-" + row["wav"],
                        "sha256": row["modes"]["candidate"]["sha256"],
                    },
                )
            )
        probes.append((text, *locations))
    blind_comparison(run, probes, *weights, seed=weights[1])


def review(run, device, log):
    cfg = read(PAIRED)
    training = read(run / "training/fit.json")
    root = Path(cfg["parent"])
    if (
        training["completed_steps"],
        training["settings"]["protocol"],
        training["settings"]["parent"],
    ) != (cfg["steps"], file_hash(PAIRED), file_hash(root)):
        raise ValueError("Incomplete training or changed protocol or starting voice")
    prior = read(ROOT / "results/carrier-voice-development.json")
    before = score_calibration(run, 0, device, log)
    curve = [score_calibration(run, s, device, log) for s in cfg["checkpoints"]]
    selected = select(curve, before)
    step = selected["step"]
    w = run / "training" / f"voice-step-{step:06d}.pt"
    write_json(
        run / "selection.json",
        {
            "selected_step": step,
            "voice_sha256": file_hash(w),
            "calibration": curve,
            "baseline": before,
        },
    )
    groups = inventories(paired=True)
    old54 = OLD / "fresh-candidate05"
    folder = run / "reviewed-carriers"
    render(folder, w, "development-carriers", old54, device, log)
    reviewed = summary(
        folder,
        w,
        groups["development-carriers"],
        "development-carriers",
        controls=old54,
    )
    transfer = {}
    for name, path in (("candidate05", BASE), ("starting", root), ("selected", w)):
        folder = run / ("transfer-" + name)
        controls = None if name == "candidate05" else run / "transfer-candidate05"
        render(folder, path, "paired-transfer", controls, device, log)
        transfer[name] = summary(
            folder, path, groups[TRANSFER], TRANSFER, controls=controls
        )
    facts = evaluate(
        run,
        step,
        Path("runs/receptionist-voice-dev-meridiem-parent"),
        device,
        log,
        FOLDER,
    )
    pitch = pitch_score(
        run / "development-pitch",
        w,
        "development",
        VOICE / "pitch-confirmations/report.json",
        device,
        log,
    )
    oldpitch = read(PITCH / "report.json")
    if any(
        pitch[k] != oldpitch[k]
        for k in ("controls_sha256", "manifest_sha256", "codec_sha256")
    ):
        raise ValueError("Pitch stimuli differ from released voice")
    f = reviewed["fields"]["candidate"]["all"]
    metrics = pitch["metrics"]
    results = [arm["fields"]["candidate"]["all"] for arm in transfer.values()]
    gates = {
        "calibration": all(selected["criteria"]),
        "reviewed_words": f["exact"] >= 40,
        "reviewed_values": f["numeric_exact"] >= 51,
        "canonical": facts["exact"] >= 49,
        "abstains": abstains(facts["abstention_transcript"]),
        "pitch": metrics["measurable"] == metrics["qualified"] == 12
        and metrics["correct_direction"] >= 5,
        "new_words": results[-1]["exact"] >= max(r["exact"] for r in results[:-1]),
        "new_values": results[-1]["numeric_exact"]
        >= max(r["numeric_exact"] for r in results[:-1]),
    }
    blind = None
    if all(gates.values()):
        listen(
            run,
            groups[TRANSFER],
            read(run / "transfer-candidate05/report.json"),
            read(run / "transfer-selected/report.json"),
            (file_hash(BASE), file_hash(w)),
        )
        blind = file_hash(run / "listen-key.json")
    write_json(
        RESULT,
        {
            "scope": "One seeded 12,000-update voice fit. The 54 familiar phrasings and previous pitch panel are repeated development measures. Six additional sentence forms were reserved before training for transfer. All scores are on generated English audio from one renderer voice. The release decision requires human listening.",
            "training": training,
            "baseline": before,
            "calibration": curve,
            "selected_step": step,
            "selected_sha256": file_hash(w),
            "reviewed_54": reviewed,
            "transfer_36": transfer,
            "canonical": facts,
            "pitch": metrics,
            "starting_pitch": prior["confirmations"]["carrier_fit"],
            "active_pitch": oldpitch["metrics"],
            "spectra": confirmation_spectra(run, oldpitch, pitch),
            "gates": gates,
            "blind_key_sha256": blind,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--calibration-step", type=int)
    group.add_argument("--replay", action="store_true")
    a = p.parse_args()
    with (
        (a.run / "review.lock").open("a") as lock,
        (a.run / "review.log").open("a") as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.calibration_step is not None:
            score_calibration(a.run, a.calibration_step, a.device, log)
        elif a.replay:
            score = read(RESULT)
            if score["training"] != read(a.run / "training/fit.json"):
                raise ValueError("Replay requires the selected training run")
            result = replay_selected_voice(
                a.run, score["selected_step"], score["selected_sha256"], a.device, log
            )
            write_json(ROOT / "results/paired-carrier-replay-development.json", result)
        else:
            review(a.run, a.device, log)
