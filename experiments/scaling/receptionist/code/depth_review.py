"""Assess the fixed endpoints of the acoustic-depth trial on matched generated speech."""

import argparse
import fcntl
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from src.admission import file_hash

from .acoustic_code_review import (
    BASE,
    PITCH,
    VOICE,
    blind_comparison,
    conditional_code_accuracy,
    confirmation_spectra,
    render_voice_interventions,
    replay_selected_voice,
)
from .carrier_data import DEPTH, DEPTH_TRANSFER, TRANSFER, inventories
from .carrier_review import SHORT, render, summary
from .clause_data import FOLDER
from .corpus import ROOT, write_json
from .depth_fit import ARMS
from .listener_review import read
from .long_voice import evaluate
from .measure import abstains, tokens
from .pitch_session import pitch_score
from .short_fact_voice import NUMERIC_WORDS, scripts
from .voice import Speaker

RESULTS = ROOT / "results"
FACT_REFS = Path("runs/receptionist-voice-dev-meridiem-parent")


def endpoint(run):
    cfg = read(DEPTH)
    fit = read(run / "fit.json")
    parent = Path(cfg["parent"])
    if (
        fit["completed_steps"],
        fit["settings"]["design"],
        fit["settings"]["parent"],
    ) != (cfg["steps"], file_hash(DEPTH), file_hash(parent)):
        raise ValueError("Expected complete registered training from the same parent")
    return cfg, fit, parent


@torch.inference_mode()
def verify_inference(weights, texts, device, *, modes=None):
    modes = modes or {name: name for name in weights if name != "parent"}
    parent = torch.load(weights["parent"], weights_only=True, map_location="cpu")
    for name, mode in modes.items():
        saved = torch.load(weights[name], weights_only=True, map_location="cpu")
        if saved["depth_mode"] != mode or saved["depth_parent"] != file_hash(
            weights["parent"]
        ):
            raise ValueError("Checkpoint belongs to a different comparison")
        if (
            any(saved[k] != v for k, v in parent.items() if k != "weights")
            or set(parent["weights"])
            != {k for k in saved["weights"] if not k.startswith("depth.")}
            or any(
                not torch.equal(saved["weights"][k], v)
                for k, v in parent["weights"].items()
            )
        ):
            raise ValueError("The parent renderer or pronunciation inventory changed")
    speakers = {}
    codec = None
    for name, w in weights.items():
        speakers[name] = Speaker(w, device, codec=codec)
        codec = speakers[name].codec
    changed = {k: torch.zeros(7, dtype=torch.long) for k in modes}
    latency = {k: [] for k in speakers}
    frames = 0
    for t in sorted(texts):
        codes = {}
        for key, speaker in speakers.items():
            start = perf_counter()
            codes[key] = speaker.prepare(t).cpu()
            latency[key].append(1000 * (perf_counter() - start))
        base = codes["parent"]
        frames += base.shape[-1]
        for k in modes:
            if base.shape != codes[k].shape or not torch.equal(
                base[:, 0], codes[k][:, 0]
            ):
                raise ValueError(f"Timing or semantic code changed on {t}")
            changed[k] += (codes[k][:, 1:] != base[:, 1:]).sum((0, 2))
    return {
        "utterances": len(texts),
        "frames_per_book": frames,
        "identical_lengths_and_code_0": True,
        "acoustic_ids_changed_from_parent": {k: v.tolist() for k, v in changed.items()},
        "whole_utterance_code_preparation_median_ms": {
            k: median(v) for k, v in latency.items()
        },
    }


def score_arm(run, name, device, log):
    cfg, _, parent = endpoint(run)
    return score_panels(
        run / name, cfg["steps"], parent, run / "fresh-parent", device, log
    )


def score_panels(folder, step, parent, depth_controls, device, log):
    previous = parent.parents[1]
    w = folder / "training" / f"voice-step-{step:06d}.pt"
    groups = inventories(depth=True)
    panels = {}
    for key, cli, split, inventory, control in (
        (
            "calibration",
            "short-facts",
            "calibration-short-facts",
            scripts(),
            SHORT / "parent",
        ),
        (
            "previous",
            "paired-transfer",
            TRANSFER,
            groups[TRANSFER],
            previous / "transfer-candidate05",
        ),
        (
            "fresh",
            "depth-transfer",
            DEPTH_TRANSFER,
            groups[DEPTH_TRANSFER],
            depth_controls,
        ),
    ):
        render(folder / key, w, cli, control, device, log, timing=key == "fresh")
        panels[key] = summary(folder / key, w, inventory, split, controls=control)
    facts = evaluate(folder, step, FACT_REFS, device, log, FOLDER)
    pitch = pitch_score(
        folder / "development-pitch",
        w,
        "development",
        VOICE / "pitch-confirmations/report.json",
        device,
        log,
    )
    old = read(PITCH / "report.json")
    if any(
        pitch[k] != old[k]
        for k in ("manifest_sha256", "controls_sha256", "codec_sha256")
    ):
        raise ValueError("Confirmation controls or recordings differ")
    write_json(
        folder / "summary.json",
        {
            **panels,
            "weight": file_hash(w),
            "canonical": facts,
            "pitch": pitch["metrics"],
            "spectra": confirmation_spectra(folder, old, pitch),
        },
    )


def listening(run, parent_folder, weights, groups):
    probes = []
    for kind in ("rough", "fresh-room", "fresh-opening"):
        sources = []
        for base, root in ((True, parent_folder), (False, run / "conditioned")):
            if kind == "rough":
                text = "I can check the room number."
                folder = root / "development-pitch"
                row = next(
                    r
                    for r in read(folder / "report.json")["audio"]
                    if r["text"] == text
                )
            else:
                field = kind.split("-")[1]
                words = sorted(t for t, info in groups.items() if info[0] == field)
                text = words[len(words) // 2]
                folder = run / "fresh-parent" if base else root / "fresh"
                source = next(
                    r for r in read(folder / "report.json")["rows"] if r["text"] == text
                )
                row = {
                    "wav": "candidate-" + source["wav"],
                    "sha256": source["modes"]["candidate"]["sha256"],
                }
            sources.append((folder, row))
        probes.append((text, *sources))
    blind_comparison(
        run,
        probes,
        file_hash(weights["parent"]),
        file_hash(weights["conditioned"]),
        seed=14537,
    )


def paired_fresh_comparison(run):
    """Count paired wins on identical recorded sentences and frozen codec references."""
    tables = {}
    for name, folder in (
        ("parent", run / "fresh-parent"),
        *[(name, run / name / "fresh") for name in ARMS],
    ):
        tables[name] = {
            r["text"]: r["modes"] for r in read(folder / "report.json")["rows"]
        }
    comparisons = {}
    for a, b in (("parent", "blind"), ("parent", "conditioned"), ARMS):
        x, y = tables[a], tables[b]
        if x.keys() != y.keys() or any(x[t]["codec"] != y[t]["codec"] for t in x):
            raise ValueError("Fresh recordings or Whisper controls differ")
        delta = [
            y[t]["candidate"]["aligned_mel_db"] - x[t]["candidate"]["aligned_mel_db"]
            for t in x
        ]
        comparisons[f"{b}_vs_{a}"] = {
            "utterances": len(delta),
            "lower_mel_error": sum(d < 0 for d in delta),
            "equal_mel_error": sum(d == 0 for d in delta),
            "median_paired_mel_difference_db": median(delta),
            "exact_sentences_gained": sum(
                x[t]["candidate"]["word_errors"] > 0
                and y[t]["candidate"]["word_errors"] == 0
                for t in x
            ),
            "exact_sentences_lost": sum(
                y[t]["candidate"]["word_errors"] > 0
                and x[t]["candidate"]["word_errors"] == 0
                for t in x
            ),
        }
    return comparisons


def revision_values(run, parent_folder, replay):
    sources = {
        "active_candidate_05": Path("runs/receptionist-candidate-05"),
        "starting": parent_folder,
        "conditioned": run / "conditioned",
    }
    return score_revision_values(sources, "conditioned", replay)


def score_revision_values(sources, selected, replay):
    paired_inputs = None
    scores = {}
    for name, root in sources.items():
        path = root / "interventions/traces.jsonl"
        if name == selected and file_hash(path) != replay["trace_sha256"]:
            raise ValueError("The integrated replay has changed")
        stimuli, correct = {}, {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["condition"] not in ("current", "revision"):
                continue
            key = (row["question"], row["condition"])
            if key in stimuli:
                raise ValueError("Repeated question and revision")
            stimuli[key] = (row["input_sha256"], row["expected_utterance"])
            want = [v for v in tokens(row["expected_utterance"]) if v in NUMERIC_WORDS]
            if not want:
                raise ValueError("Expected a factual time or room number")
            got = [v for v in tokens(row["transcript"]) if v in NUMERIC_WORDS]
            correct[key] = want == got
        if len(stimuli) != 180 or (
            paired_inputs is not None and paired_inputs != stimuli
        ):
            raise ValueError("Mismatched current and revised calls")
        pairs = [
            (hit, correct[(q, "revision")])
            for (q, cond), hit in correct.items()
            if cond == "current"
        ]
        if len(pairs) != 90:
            raise ValueError("Expected ninety audio revision pairs")
        scores[name] = {
            "matched_pairs": len(pairs),
            "both_values_correct": sum(a and b for a, b in pairs),
            "current_value_correct": sum(a for a, b in pairs),
            "revision_value_correct": sum(b for a, b in pairs),
            "traces_sha256": file_hash(path),
        }
        paired_inputs = stimuli
    return scores


def summarize(run, device, log):
    cfg, fit, parent = endpoint(run)
    weights = {
        "parent": parent,
        **{
            name: run / name / "training" / f"voice-step-{cfg['steps']:06d}.pt"
            for name in ARMS
        },
    }
    prior = read(RESULTS / "paired-carrier-development.json")
    if prior["selected_sha256"] != file_hash(parent):
        raise ValueError("Parent scores belong to another renderer")
    groups = inventories(depth=True)
    fresh = summary(
        run / "fresh-parent", parent, groups[DEPTH_TRANSFER], DEPTH_TRANSFER
    )
    active = run / "fresh-active"
    render(active, BASE, "depth-transfer", run / "fresh-parent", device, log)
    active_fresh = summary(
        active,
        BASE,
        groups[DEPTH_TRANSFER],
        DEPTH_TRANSFER,
        controls=run / "fresh-parent",
    )
    # Reference timing is a diagnostic intervention. The decision criteria use predicted timing.
    timed = run / "timed-parent"
    render(
        timed, parent, "depth-transfer", run / "fresh-parent", device, log, timing=True
    )
    matched = summary(
        timed,
        parent,
        groups[DEPTH_TRANSFER],
        DEPTH_TRANSFER,
        controls=run / "fresh-parent",
    )
    if matched["fields"]["candidate"] != fresh["fields"]["candidate"]:
        raise ValueError("Repeated free-running baseline scores differ")
    arms = {name: read(run / name / "summary.json") for name in ARMS}
    if any(arm["weight"] != file_hash(weights[name]) for name, arm in arms.items()):
        raise ValueError("Arm was scored with another renderer")
    a = arms["conditioned"]
    baseline = fresh["fields"]["candidate"]["all"]
    child = a["fresh"]["fields"]["candidate"]["all"]
    gates = {
        "fresh_values": child["numeric_exact"] >= baseline["numeric_exact"],
        "canonical_diagnostic": a["canonical"]["exact"] >= 47,
        "speaks_abstention": abstains(a["canonical"]["abstention_transcript"]),
        "pitch": a["pitch"]["qualified"] == a["pitch"]["measurable"] == 12
        and a["pitch"]["correct_direction"] >= 6,
        "fresh_mel": child["median_aligned_mel_db"] < baseline["median_aligned_mel_db"],
        "rough_mel": a["spectra"]["original_rough_line"]["challenger"]
        < prior["spectra"]["original_rough_line"]["challenger"],
    }
    if all(gates.values()):
        listening(run, parent.parents[1], weights, groups[DEPTH_TRANSFER])
    texts = set(groups[DEPTH_TRANSFER])
    texts.update(
        r["text"]
        for r in read(parent.parents[1] / "development-pitch/report.json")["audio"]
    )
    texts.update(
        r["text"]
        for r in read(
            parent.parents[1] / f"dev-{prior['selected_step']:06d}/report.json"
        )["phrases"]
    )
    replay = read(RESULTS / "depth-voice-replay.json")
    if replay["weights"]["voice"] != a["weight"]:
        raise ValueError("Replay used another voice")
    policy = {
        "diagnostic": all(gates.values()),
        "canonical_release": a["canonical"]["exact"] >= 49,
        "fresh_words": child["exact"] >= baseline["exact"],
        "handbook_revisions": replay["challenger"]["scores"][
            "both_versions_spoken_correct"
        ]
        >= replay["parent_scores"]["both_versions_spoken_correct"],
        "favorable_human_listen": None,
    }
    curve = [read(run / f"curve-{s:06d}.json") for s in (0, *cfg["snapshots"])]
    for row, step in zip(curve, (0, *cfg["snapshots"]), strict=True):
        if row["step"] != step or any(
            row[k] != curve[0][k]
            for k in ("manifest", "target_bank", "valid_frames", "utterances")
        ):
            raise ValueError("The convergence measurements used different recordings")
        for mode, score in row["scores"].items():
            weight = (
                parent
                if step == 0
                else run / mode / "training" / f"voice-step-{step:06d}.pt"
            )
            if score["weight"] != file_hash(weight):
                raise ValueError("Calibration curve checkpoint changed")
    write_json(
        RESULTS / "depth-voice-development.json",
        {
            "scope": "Single seed, one English renderer voice. Final checkpoints fixed before training. Fresh set contains six newly reserved phrasings. Spectral error and Whisper transcripts are proxy outcomes. Pitch directions are scored only on the twelve qualified pairs.",
            "training": fit,
            "reference_timed_calibration": curve,
            "starting": {
                "canonical": prior["canonical"],
                "pitch": prior["pitch"],
                "spectra": prior["spectra"],
                "calibration": next(
                    r
                    for r in prior["calibration"]
                    if r["step"] == prior["selected_step"]
                ),
                "previous": prior["transfer_36"]["selected"],
                "fresh": fresh,
                "fresh_reference_timing": matched["fields"]["candidate_teacher_timing"],
            },
            "arms": arms,
            "active_candidate_05_fresh": active_fresh,
            "paired_fresh_comparisons": paired_fresh_comparison(run),
            "verification": verify_inference(weights, texts, device),
            "own_prefix_code_accuracy": conditional_code_accuracy(weights, device),
            "diagnostic_listening_criteria": gates,
            "release_criteria": policy,
            "blind_key_sha256": file_hash(run / "listen-key.json")
            if all(gates.values())
            else None,
            "replay_sha256": file_hash(RESULTS / "depth-voice-replay.json"),
            "spoken_numeric_values_on_revision_replay": revision_values(
                run, parent.parents[1], replay
            ),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "action", choices=("parent", *ARMS, "render-replay", "replay", "summary")
    )
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    run = args.run
    run.mkdir(exist_ok=True, parents=True)
    with (
        (run / (args.action + ".lock")).open("a") as lock,
        (run / (args.action + ".log")).open("a") as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "parent":
            render(
                run / "fresh-parent",
                Path(read(DEPTH)["parent"]),
                "depth-transfer",
                None,
                args.device,
                log,
            )
        elif args.action in ARMS:
            score_arm(run, args.action, args.device, log)
        elif args.action in ("render-replay", "replay"):
            cfg, _, _ = endpoint(run)
            folder = run / "conditioned"
            step = cfg["steps"]
            sha = file_hash(folder / "training" / f"voice-step-{step:06d}.pt")
            if args.action == "render-replay":
                render_voice_interventions(folder, step, sha, args.device, log)
            else:
                write_json(
                    RESULTS / "depth-voice-replay.json",
                    replay_selected_voice(folder, step, sha, args.device, log),
                )
        else:
            summarize(run, args.device, log)
