"""Select a factual voice on calibration, then score unseen English forms and standard replies."""

import argparse
import fcntl
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch

from src.admission import file_hash

from .acoustic_code_review import (
    BASE,
    PITCH,
    VOICE,
    confirmation_spectra,
    listening,
    replay_selected_voice,
)
from .carrier_data import DESIGN, inventories
from .carrier_fit import PARENT
from .clause_data import FOLDER
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .long_voice import command, evaluate
from .measure import abstains, edits, tokens
from .pitch_session import pitch_score
from .short_fact_voice import NUMERIC_WORDS, admitted
from .short_fact_voice import scripts as calibration_scripts
from .voice import CODEC

SHORT = Path("runs/receptionist-short-fact-voice-01")


def render(folder, weight, panel, controls, device, log, *, timing=False):
    if not folder.exists():
        with TemporaryDirectory(dir=folder.parent) as tmp:
            tmpout = Path(tmp) / "audio"
            args = [tmpout, "--voice", weight, "--device", device, "--" + panel]
            if controls:
                args.extend(["--controls", controls])
            if timing:
                args.append("--reference-timing")
            command("clause_review", args, log)
            tmpout.rename(folder)
    return read(folder / "report.json")


def summary(folder, weight, phrases, split, *, controls=None):
    report = read(folder / "report.json")
    refhash = file_hash(WORK / FOLDER / split / "manifest.json")
    if (
        (
            report["voice_sha256"],
            report["codec_sha256"],
            report["references_sha256"],
            report["split"],
        )
        != (file_hash(weight), file_hash(CODEC), refhash, split)
        or {r["text"] for r in report["rows"]} != phrases.keys()
        or len(report["rows"]) != len(phrases)
    ):
        raise ValueError(
            "Calibration and development need their complete matching references"
        )
    out = {}
    for mode in report["scores"]:
        values = []
        for r in report["rows"]:
            m = r["modes"][mode]
            path = ((controls or folder) if mode == "codec" else folder) / (
                mode + "-" + r["wav"]
            )
            if file_hash(path) != m["sha256"]:
                raise ValueError(f"Waveform differs from scored output: {path}")
            words = tokens(r["text"])
            heard = tokens(m["transcript"])
            field, _, spelled, *_ = phrases[r["text"]]
            value = tokens(spelled)
            if words[-len(value) :] != value or any(
                w in NUMERIC_WORDS for w in words[: -len(value)]
            ):
                raise ValueError("The factual evaluation expects the number at the end")
            prefix = words[: -len(value)]
            candidate_prefix = [w for w in heard if w not in NUMERIC_WORDS]
            numeric = [w for w in heard if w in NUMERIC_WORDS] == value
            values.append(
                (
                    field,
                    len(prefix),
                    edits(prefix, candidate_prefix),
                    numeric,
                    words == heard,
                    m["aligned_mel_db"],
                )
            )
        out[mode] = {}
        for field in ("all", "opening", "closing", "room"):
            rows = [v for v in values if field == "all" or v[0] == field]
            out[mode][field] = {
                "utterances": len(rows),
                "carrier_exact": sum(v[2] == 0 for v in rows),
                "carrier_wer": sum(v[2] for v in rows) / sum(v[1] for v in rows),
                "numeric_exact": sum(v[3] for v in rows),
                "exact": sum(v[4] for v in rows),
                "median_aligned_mel_db": median(v[5] for v in rows),
            }
    return {
        "voice_sha256": file_hash(weight),
        "report_sha256": file_hash(folder / "report.json"),
        "scores": report["scores"],
        "fields": out,
    }


def review(run, device, log):
    cfg = read(DESIGN)
    training = read(run / "training/fit.json")
    if (
        training["completed_steps"] != cfg["steps"]
        or training["provenance"]["design"] != file_hash(DESIGN)
        or training["provenance"]["parent"] != file_hash(PARENT)
        or training["provenance"]["codec"] != file_hash(CODEC)
    ):
        raise ValueError("Expected a completed carrier voice fit")
    reference = read(ROOT / "results/short-fact-voice-calibration.json")
    if admitted() != reference["manifest_sha256"]:
        raise ValueError("The short calibration references changed")
    short = calibration_scripts()
    control = SHORT / "parent"
    prior = summary(
        SHORT / "own-prefix", PARENT, short, "calibration-short-facts", controls=control
    )
    if prior["report_sha256"] != reference["arms"]["own-prefix"]["report_sha256"]:
        raise ValueError("Expected original parent calibration")
    curve = []
    for step in cfg["checkpoints"]:
        w = run / "training" / f"voice-step-{step:06d}.pt"
        dest = run / f"short-{step:06d}"
        render(dest, w, "short-facts", control, device, log)
        curve.append(
            {
                "step": step,
                **summary(dest, w, short, "calibration-short-facts", controls=control),
            }
        )

    def rank(row):
        metrics = row["fields"]["candidate"]["all"]
        return (
            -max(
                0,
                prior["fields"]["candidate"]["all"]["numeric_exact"]
                - metrics["numeric_exact"],
            ),
            -row["scores"]["candidate"]["wer"],
            -metrics["median_aligned_mel_db"],
            -row["step"],
        )

    selected = max(curve, key=rank)
    step = selected["step"]
    w = run / "training" / f"voice-step-{step:06d}.pt"
    write_json(
        run / "selection.json",
        {
            "selected_step": step,
            "voice_sha256": file_hash(w),
            "parent": prior,
            "curve": curve,
        },
    )
    old, new = (
        torch.load(v, weights_only=True, map_location="cpu") for v in (PARENT, w)
    )
    if (
        any(
            new[k] != old[k]
            for k in (
                "voice",
                "language",
                "lexicon",
                "timing_residual",
                "acoustic_residual",
            )
        )
        or new["weights"].keys() != old["weights"].keys()
    ):
        raise ValueError("Voice identity, pronunciation or architecture changed")
    fresh = inventories()["development-carriers"]
    panels = {}
    for arm, weight in (
        ("candidate05", BASE),
        ("own-prefix", PARENT),
        ("carrier-fit", w),
    ):
        dest = run / ("fresh-" + arm)
        controls = None if arm == "candidate05" else run / "fresh-candidate05"
        render(dest, weight, "development-carriers", controls, device, log)
        panels[arm] = summary(
            dest, weight, fresh, "development-carriers", controls=controls
        )
    timing = {}
    for name, weight in (("parent", PARENT), ("selected", w)):
        dest = run / ("timing-" + name)
        render(dest, weight, "short-facts", control, device, log, timing=True)
        timing[name] = summary(
            dest, weight, short, "calibration-short-facts", controls=control
        )
        if "candidate_teacher_timing" not in timing[name]["fields"]:
            raise ValueError("Missing reference-duration intervention")
        free = read(
            (run / f"short-{step:06d}" if name == "selected" else SHORT / "own-prefix")
            / "report.json"
        )
        fixed = read(dest / "report.json")
        if [(r["text"], r["modes"]["candidate"]["sha256"]) for r in free["rows"]] != [
            (r["text"], r["modes"]["candidate"]["sha256"]) for r in fixed["rows"]
        ]:
            raise ValueError("Timing intervention's free-running control changed")
    facts = evaluate(
        run,
        step,
        Path("runs/receptionist-voice-dev-meridiem-parent"),
        device,
        log,
        FOLDER,
    )
    controls = VOICE / "pitch-confirmations/report.json"
    pitch = pitch_score(
        run / "development-pitch", w, "development", controls, device, log
    )
    prior_pitch = read(PITCH / "report.json")
    if any(
        pitch[k] != prior_pitch[k]
        for k in ("controls_sha256", "manifest_sha256", "codec_sha256")
    ):
        raise ValueError("Confirmation panel changed")
    active = panels["candidate05"]
    fit = panels["carrier-fit"]
    gates = {
        "fresh_wer": fit["scores"]["candidate"]["wer"]
        < active["scores"]["candidate"]["wer"],
        "fresh_numbers": fit["fields"]["candidate"]["all"]["numeric_exact"]
        >= active["fields"]["candidate"]["all"]["numeric_exact"],
        "canonical_words": facts["exact"] >= 49,
        "abstains": abstains(facts["abstention_transcript"]),
        "pitch": pitch["metrics"]["correct_direction"] >= 4
        and pitch["metrics"]["measurable"] == prior_pitch["metrics"]["qualified"],
    }
    blind = None
    if all(gates.values()):
        probes = []
        text = min(
            t
            for t, rec in fresh.items()
            if rec[0] == "closing" and t.startswith("The time")
        )
        for arm in ("candidate05", "carrier-fit"):
            dest = run / ("fresh-" + arm)
            row = next(
                r for r in read(dest / "report.json")["rows"] if r["text"] == text
            )
            probes.append(
                (
                    dest,
                    {
                        "wav": "candidate-" + row["wav"],
                        "sha256": row["modes"]["candidate"]["sha256"],
                    },
                )
            )
        listening(
            run,
            prior_pitch,
            pitch,
            read(VOICE / "dev-facts/report.json"),
            read(run / f"dev-{step:06d}/report.json"),
            step,
            seed=file_hash(w),
            extra_probe=(text, *probes),
        )
        blind = file_hash(run / "listen-key.json")
    write_json(
        ROOT / "results/carrier-voice-development.json",
        {
            "scope": "One renderer fit in the same American-English voice. Fresh development uses nine unseen forms and development-partition values. Whisper and spectral distance score direct model output. Reference-duration renders use the teacher only in the diagnostic arm.",
            "training": training,
            "selected_step": step,
            "selected_sha256": file_hash(w),
            "calibration": curve,
            "initial_calibration": prior,
            "fresh": panels,
            "timing": timing,
            "canonical": facts,
            "confirmations": {
                "candidate05": prior_pitch["metrics"],
                "carrier_fit": pitch["metrics"],
            },
            "confirmation_spectra": confirmation_spectra(run, prior_pitch, pitch),
            "automatic_listening_criteria": gates,
            "blind_key_sha256": blind,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--replay",
        action="store_true",
        help="Score the selected voice on the 630 matched handbook interventions",
    )
    a = p.parse_args()
    with (
        (a.run / "review.lock").open("a") as lock,
        (a.run / "review.log").open("a") as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.replay:
            report = read(ROOT / "results/carrier-voice-development.json")
            if report["training"] != read(a.run / "training/fit.json"):
                raise ValueError("The development scorecard belongs to a different fit")
            replay = replay_selected_voice(
                a.run, report["selected_step"], report["selected_sha256"], a.device, log
            )
            write_json(ROOT / "results/carrier-voice-replay-development.json", replay)
        else:
            review(a.run, a.device, log)
