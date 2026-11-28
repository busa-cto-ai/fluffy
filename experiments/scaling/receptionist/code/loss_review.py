"""Select acoustic loss weights on calibration and evaluate their spoken consequences."""

import argparse
import fcntl
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from src.admission import file_hash

from .acoustic_code_review import (
    BASE,
    PITCH,
    blind_comparison,
    render_voice_interventions,
    replay_selected_voice,
)
from .carrier_data import LOSS_BALANCE, LOSS_TRANSFER, inventories
from .carrier_review import SHORT, render, summary
from .clause_data import FOLDER
from .corpus import ROOT, write_json
from .depth_curve import score as code_curve
from .depth_review import score_panels, score_revision_values, verify_inference
from .listener_review import read
from .long_voice import command
from .measure import abstains
from .paired_voice import CONTROLS
from .pitch_session import pitch_score
from .short_fact_voice import scripts
from .support_audio import completed
from .voiced_transitions import compare as measure_transitions

OLD = Path("runs/receptionist-depth-01")
RESULTS = ROOT / "results"


def calibrate(folder, weight, device, log):
    panel = folder / "calibration"
    control = SHORT / "parent"
    render(panel, weight, "short-facts", control, device, log)
    words = summary(
        panel, weight, scripts(), "calibration-short-facts", controls=control
    )
    pitch = pitch_score(
        folder / "calibration-pitch",
        weight,
        "calibration",
        CONTROLS / "calibration-intonation-contrasts.json",
        device,
        log,
    )
    facts = words["fields"]["candidate"]["all"]
    metrics = pitch["metrics"]
    return {
        "weight": file_hash(weight),
        "facts": facts,
        "wer": words["scores"]["candidate"]["wer"],
        "pitch": metrics,
        "eligible": facts["exact"] >= 38
        and facts["numeric_exact"] >= 47
        and metrics["measurable"] == metrics["qualified"] == 16,
        "short_report": words["report_sha256"],
        "pitch_report": file_hash(folder / "calibration-pitch/report.json"),
    }


def transcript_agreement(folder):
    """Count errors against the prompt on the very same candidate and control lines."""
    counts = Counter()
    for row in read(folder / "report.json")["rows"]:
        control = row["modes"]["codec"]["word_errors"] == 0
        generated = row["modes"]["candidate"]["word_errors"] == 0
        category = {
            (True, True): "both_exact",
            (True, False): "only_codec_exact",
            (False, True): "only_generator_exact",
            (False, False): "both_missed",
        }
        counts[category[control, generated]] += 1
    return dict(counts)


def select(rows):
    choices = [name for name in rows if name != "standard"]

    def order(name):
        row = rows[name]
        return (
            not row["eligible"],
            -row["pitch"]["correct_direction"],
            row["facts"]["median_aligned_mel_db"],
            row["wer"],
            name,
        )

    return min(choices, key=order)


def deletion_replay(run, weight, device, log):
    base = Path(read(ROOT / "data/support-deletion.json")["reader"])
    previous = Path(read(ROOT / "data/response-support.json")["features"])
    reader = read(RESULTS / "response-support-development.json")
    learned = Path(reader["reader_path"])
    if file_hash(learned) != reader["reader_sha256"]:
        raise ValueError("Selected support reader changed")
    panel = "support-deletion"
    outcomes = {}
    for label, original, path in (
        ("native", previous / "baseline" / panel, base),
        ("response_support", learned.parents[1] / panel, learned),
    ):
        before = read(original / "report.json")
        folder = run / ("deletion-" + label)
        expected = {**before["weights"], "voice": file_hash(weight)}
        sources = {k: BASE.parent / (k + ".pt") for k in expected}
        sources.update(reader=path, voice=weight)
        if (
            before["weights"]["voice"] != file_hash(BASE)
            or {k: file_hash(v) for k, v in sources.items()} != expected
        ):
            raise ValueError(
                "Voice-only replay changed a reader, listener or retriever"
            )
        if not folder.exists():
            with TemporaryDirectory(dir=run) as tmp:
                staged = Path(tmp) / panel
                args = [
                    staged,
                    "--panel",
                    panel,
                    "--reader-query",
                    before["reader_query"],
                    "--speech-folder",
                    FOLDER,
                    "--device",
                    device,
                ]
                for k, v in sources.items():
                    args.extend(["--" + k, v])
                command("evaluate", args, log)
                staged.rename(folder)
        report = read(folder / "report.json")
        if report["weights"] != expected or any(
            report[k] != before[k]
            for k in (
                "panel",
                "split",
                "recordings",
                "trials",
                "reader_query",
                "speech_folder",
            )
        ):
            raise ValueError(
                "Incorrect deletion microphone inputs, weights or trial count"
            )

        def index(root):
            rows = [
                json.loads(l) for l in (root / "traces.jsonl").read_text().splitlines()
            ]
            table = {(r["question"], r["condition"]): r for r in rows}
            if len(table) != len(rows) or len(table) != 72:
                raise ValueError("Incomplete deletion panel")
            return table

        a, b = index(original), index(folder)
        if a.keys() != b.keys():
            raise ValueError("Unmatched deletion recordings")
        for k, row in b.items():
            other = a[k]
            if any(
                row[t] != other[t]
                for t in ("input_sha256", "expected", "expected_utterance")
            ) or any(
                row["result"].get(t) != other["result"].get(t)
                for t in (
                    "site",
                    "day",
                    "field",
                    "query",
                    "candidates",
                    "source",
                    "version",
                    "evidence",
                    "label",
                )
            ):
                raise ValueError(
                    "Changing voice altered a deletion stimulus or upstream decision"
                )
        outcomes[label] = {
            "original": before["scores"],
            "selected_voice": report["scores"],
            "original_triplets": completed(original),
            "selected_voice_triplets": completed(folder),
            "matched_trials": len(b),
            "original_trace": file_hash(original / "traces.jsonl"),
            "selected_trace": file_hash(folder / "traces.jsonl"),
        }
    write_json(run / "reader-voice-cross.json", outcomes)


def blind_listen(run, folder, weight, phrases):
    rough = "I can check the room number."

    def pitch_line(loc):
        return loc, next(
            r for r in read(loc / "report.json")["audio"] if r["text"] == rough
        )

    probes = [(rough, pitch_line(PITCH), pitch_line(folder / "development-pitch"))]
    for field in ("opening", "room"):
        texts = sorted(k for k, v in phrases.items() if v[0] == field)
        text = texts[len(texts) // 2]
        files = []
        for directory in (run / "transfer-active", folder / "transfer"):
            row = next(
                r for r in read(directory / "report.json")["rows"] if r["text"] == text
            )
            files.append(
                (
                    directory,
                    {
                        "wav": "candidate-" + row["wav"],
                        "sha256": row["modes"]["candidate"]["sha256"],
                    },
                )
            )
        probes.append((text, *files))
    blind_comparison(
        run, probes, file_hash(BASE), file_hash(weight), seed=file_hash(weight)
    )


def review(run, device, workers):
    cfg = read(LOSS_BALANCE)
    training = read(run / "fit.json")
    step = cfg["steps"]
    parent = Path(cfg["parent"])
    if (
        training["completed_steps"],
        training["settings"]["design"],
        training["settings"]["parent"],
    ) != (step, file_hash(LOSS_BALANCE), file_hash(parent)):
        raise ValueError("Expected the registered complete acoustic run")
    old = read(RESULTS / "depth-voice-development.json")
    for k in (
        "codec",
        "parent",
        "seed",
        "banks",
        "training_manifests",
        "trainable_per_arm",
        "depth",
        "renderer",
        "pitch_loss",
    ):
        if training["settings"][k] != old["training"]["settings"][k]:
            raise ValueError(
                "Starting voice, sample inventory or frozen architecture changed"
            )
    weights = {
        name: run / name / "training" / f"voice-step-{step:06d}.pt"
        for name in cfg["arms"]
    }
    phrases = inventories(loss_balance=True)[LOSS_TRANSFER]
    references = {}
    repeated = OLD / "conditioned" / "training" / f"voice-step-{step:06d}.pt"
    if file_hash(repeated) != old["arms"]["conditioned"]["weight"]:
        raise ValueError(
            "Previous standard-loss checkpoint differs from published score"
        )
    with (run / "references.log").open("a") as log:
        for label, w, ctr in (
            ("parent", parent, None),
            ("active", BASE, run / "transfer-parent"),
            ("prior-standard", repeated, run / "transfer-parent"),
        ):
            loc = run / ("transfer-" + label)
            render(loc, w, "loss-transfer", ctr, device, log, timing=label == "parent")
            references[label] = summary(loc, w, phrases, LOSS_TRANSFER, controls=ctr)

    def calibration(name):
        with (run / name / "review.log").open("a") as log:
            return calibrate(run / name, weights[name], device, log)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        curves = dict(zip(weights, pool.map(calibration, weights), strict=True))
    selected = select(curves)
    decision = {
        "selected": selected,
        "calibration": curves,
        "design": file_hash(LOSS_BALANCE),
    }
    choice = run / "selection.json"
    if choice.exists() and read(choice) != decision:
        raise ValueError("Previously recorded calibration selection differs")
    write_json(choice, decision)

    def assess(name):
        folder = run / name
        with (folder / "review.log").open("a") as log:
            score_panels(folder, step, parent, OLD / "fresh-parent", device, log)
            render(
                folder / "transfer",
                weights[name],
                "loss-transfer",
                run / "transfer-parent",
                device,
                log,
                timing=True,
            )
        return {
            **read(folder / "summary.json"),
            "transfer": summary(
                folder / "transfer",
                weights[name],
                phrases,
                LOSS_TRANSFER,
                controls=run / "transfer-parent",
            ),
        }

    def interventions():
        with (run / "interventions.log").open("a") as log:
            render_voice_interventions(
                run / selected, step, file_hash(weights[selected]), device, log
            )

    def cross():
        with (run / "deletion.log").open("a") as log:
            deletion_replay(run, weights[selected], device, log)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        replay_job = pool.submit(interventions)
        arm_jobs = {
            name: pool.submit(assess, name)
            for name in [selected, *[n for n in weights if n != selected]]
        }
        cross_job = pool.submit(cross)
        arms = {name: job.result() for name, job in arm_jobs.items()}
        replay_job.result()
        cross_job.result()
    with (run / "interventions.log").open("a") as log:
        replay = replay_selected_voice(
            run / selected, step, file_hash(weights[selected]), device, log
        )
    numeric = score_revision_values(
        {
            "candidate_05": Path("runs/receptionist-candidate-05"),
            "starting": parent.parents[1],
            selected: run / selected,
        },
        selected,
        replay,
    )
    score = arms[selected]
    new = score["transfer"]["fields"]["candidate"]["all"]
    before = references["parent"]["fields"]["candidate"]["all"]
    gates = {
        "calibration": curves[selected]["eligible"],
        "abstains": abstains(score["canonical"]["abstention_transcript"]),
        "canonical": score["canonical"]["exact"] >= 49,
        "pitch": score["pitch"]["correct_direction"] >= 6
        and score["pitch"]["measurable"] == score["pitch"]["qualified"] == 12,
        "new_values": new["numeric_exact"] >= before["numeric_exact"],
        "new_spectrum": new["median_aligned_mel_db"] < before["median_aligned_mel_db"],
        "rough_spectrum": score["spectra"]["original_rough_line"]["challenger"]
        < old["starting"]["spectra"]["original_rough_line"]["challenger"],
    }
    if all(gates.values()):
        blind_listen(run, run / selected, weights[selected], phrases)
    canonical = read(run / selected / f"dev-{step:06d}" / "report.json")["phrases"]
    pitch = read(run / selected / "development-pitch/report.json")["audio"]
    texts = set(phrases) | {r["text"] for r in canonical + pitch}
    scores = replay["challenger"]["scores"]
    curves_by_step = []
    for t in [0, *cfg["snapshots"]]:
        path = run / f"curve-{t:06d}.json"
        if not path.exists():
            code_curve(run, t, device, loss_balance=True)
        report = read(path)
        expected = (
            {"parent": file_hash(parent)}
            if t == 0
            else {
                k: file_hash(run / k / "training" / f"voice-step-{t:06d}.pt")
                for k in weights
            }
        )
        if (
            {k: v["weight"] for k, v in report["scores"].items()} != expected
            or report["step"] != t
            or report["manifest"] != old["reference_timed_calibration"][0]["manifest"]
        ):
            raise ValueError("Convergence measurements do not match the current run")
        curves_by_step.append(report)
    write_json(
        RESULTS / "voice-loss-balance-development.json",
        {
            "scope": "One seed and one English reference voice. All arms use predicted timing for criteria. Six newly reserved sentence forms test transfer. Whisper exactness and waveform distance are acoustic proxies.",
            "training": training,
            "selection": decision,
            "code_calibration": curves_by_step,
            "references": references,
            "prior_standard_comparable_panels": {
                key: old["arms"]["conditioned"][key]
                for key in ("canonical", "pitch", "fresh", "previous")
            },
            "transfer_transcripts_against_codec": {
                name: transcript_agreement(path)
                for name, path in {
                    "starting": run / "transfer-parent",
                    "candidate_05": run / "transfer-active",
                    **{name: run / name / "transfer" for name in weights},
                }.items()
            },
            "arms": arms,
            "frozen_path": verify_inference(
                {"parent": parent, **weights},
                texts,
                device,
                modes={k: r["mode"] for k, r in cfg["arms"].items()},
            ),
            "voiced_transitions": measure_transitions(
                run / "transfer-parent",
                {
                    "starting": run / "transfer-parent",
                    **{name: run / name / "transfer" for name in weights},
                },
            ),
            "listening_criteria": gates,
            "blind_key_sha256": file_hash(run / "listen-key.json")
            if all(gates.values())
            else None,
            "integrated": {
                "voice": file_hash(weights[selected]),
                "ordinary": replay,
                "numeric": numeric,
                "deletions": read(run / "reader-voice-cross.json"),
            },
            "release_criteria": {
                "listening_eligible": all(gates.values()),
                "preferred_by_listener": None,
                "both_version_transcripts": scores["both_versions_spoken_correct"]
                >= replay["parent_scores"]["both_versions_spoken_correct"],
                "both_version_values": numeric[selected]["both_values_correct"]
                >= numeric["candidate_05"]["both_values_correct"],
                "empty": scores["empty"]["spoken_correct"]
                == scores["empty"]["total"]
                == 90,
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    a = p.parse_args()
    with (a.run / "review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        review(a.run, a.device, a.workers)
