"""Score the pitch direction and words in the same free-running question and statement waveforms."""

import argparse
import json
import random
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash

from .clause_data import FOLDER
from .corpus import ROOT, WORK, write_json
from .measure import edits, tokens
from .prosody_pairs import terminal_movement
from .voice import CODEC, Speaker, read_pcm
from .voice_comparison import write_at_matched_level

CONTROLS = ROOT / "results/intonation-targets.json"
PROTOCOL = ROOT / "data/intonation-fit.json"


def stimuli(panel, controls):
    if panel == "development":
        refs = WORK / "pitch-confirmations-v1"
        data = json.loads(controls.read_text())
        if data["reference_manifest"] != file_hash(refs / "manifest.json") or data[
            "codec_sha256"
        ] != file_hash(CODEC):
            raise ValueError("Mismatched development pitch controls")
        pairs = {
            r["words"]: (r["question_minus_statement"]["codec"], r["qualified"])
            for r in data["pairs"]
        }
    else:
        split = panel + "-intonation"
        refs = WORK / FOLDER / split
        admitted = json.loads(CONTROLS.read_text())
        spec = admitted["splits"][split]
        if (
            admitted["codec_sha256"] != file_hash(CODEC)
            or spec["audio_manifest_sha256"] != file_hash(refs / "manifest.json")
            or spec["trace_sha256"] != file_hash(controls)
        ):
            raise ValueError("Mismatched pitch pair inventory")
        pairs = {
            r["words"]: (r["contrast"]["codec"], r["qualified"])
            for r in json.loads(controls.read_text())
        }
    manifest = refs / "manifest.json"
    rows = json.loads(manifest.read_text())
    if {r["text"] for r in rows} != {
        w + mark for w in pairs for mark in (".", "?")
    } or len(rows) != 2 * len(pairs):
        raise ValueError("Incomplete matched audio panel")
    return rows, pairs, manifest


@torch.inference_mode()
def score(out, voice, panel, controls, device):
    rows, pairs, manifest = stimuli(panel, controls)
    speaker = Speaker(voice, device)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    out.mkdir(parents=True, exist_ok=False)
    audio = []
    movement = {}
    for row in rows:
        text = row["text"]
        if speaker.phones(text) != row["phones"]:
            raise ValueError("Phone sequence differs from the reference")
        pcm = torch.cat(list(speaker.chunks(text))).numpy()
        wav = out / row["wav"]
        write_wav(wav, pcm)
        heard = asr(wav)
        movement[text] = terminal_movement(pcm)
        words = tokens(text)
        audio.append(
            {
                "text": text,
                "transcript": heard,
                "word_errors": edits(words, tokens(heard)),
                "words": len(words),
                "terminal_movement": movement[text],
                "wav": row["wav"],
                "sha256": file_hash(wav),
            }
        )
    contrasts = []
    for words, (target, qualified) in pairs.items():
        a, b = movement[words + "?"], movement[words + "."]
        diff = a - b if a is not None and b is not None else None
        contrasts.append(
            {
                "words": words,
                "qualified": qualified,
                "target": target,
                "generated": diff,
            }
        )
    subset = [r for r in contrasts if r["qualified"]]
    measured = [r for r in subset if r["generated"] is not None]
    errors = [abs(r["target"] - r["generated"]) for r in measured]
    word_errors = sum(r["word_errors"] for r in audio)
    total = sum(r["words"] for r in audio)
    metrics = {
        "utterances": len(audio),
        "exact": sum(r["word_errors"] == 0 for r in audio),
        "word_errors": word_errors,
        "reference_words": total,
        "wer": word_errors / total,
        "pairs": len(contrasts),
        "qualified": len(subset),
        "measurable": len(measured),
        "correct_direction": sum(r["target"] * r["generated"] > 0 for r in measured),
        "rising_correct": sum(r["generated"] > 0 and r["target"] > 0 for r in measured),
        "rising_total": sum(r["target"] > 0 for r in subset),
        "falling_correct": sum(
            r["generated"] < 0 and r["target"] < 0 for r in measured
        ),
        "falling_total": sum(r["target"] < 0 for r in subset),
        "median_absolute_error_semitones": median(errors) if errors else None,
    }
    write_json(
        out / "report.json",
        {
            "panel": panel,
            "voice_sha256": file_hash(voice),
            "codec_sha256": file_hash(CODEC),
            "controls_sha256": file_hash(controls),
            "manifest_sha256": file_hash(manifest),
            "metrics": metrics,
            "contrasts": contrasts,
            "audio": audio,
        },
    )


def select(run, parent):
    parent_hash = file_hash(parent)
    baseline = json.loads((run / "calibration-parent/report.json").read_text())
    trace = json.loads((run / "training/fit.json").read_text())
    if (
        baseline["voice_sha256"] != parent_hash
        or trace["parent_sha256"] != parent_hash
        or trace["protocol_sha256"] != file_hash(PROTOCOL)
    ):
        raise ValueError("Different parent or protocol")
    base = baseline["metrics"]
    if base["qualified"] != 16 or base["correct_direction"] != 10:
        raise ValueError("Unexpected parent calibration baseline")
    curve = []
    for step in (3000, 6000, 9000):
        path = run / "training" / f"voice-step-{step:06d}.pt"
        result = json.loads(
            (run / f"calibration-{step:06d}" / "report.json").read_text()
        )
        if result["voice_sha256"] != file_hash(path) or any(
            result[k] != baseline[k]
            for k in ("panel", "controls_sha256", "manifest_sha256", "codec_sha256")
        ):
            raise ValueError("Calibration and trained checkpoint disagree")
        m = result["metrics"]
        ok = (
            m["measurable"] == base["qualified"] == m["qualified"]
            and m["correct_direction"] > base["correct_direction"]
            and m["median_absolute_error_semitones"]
            < base["median_absolute_error_semitones"]
            and m["word_errors"] <= base["word_errors"]
        )
        curve.append(
            {
                "step": step,
                "voice_sha256": result["voice_sha256"],
                "metrics": m,
                "eligible": ok,
            }
        )
    eligible = [r for r in curve if r["eligible"]]
    best = min(
        eligible or curve,
        key=lambda r: (
            -r["metrics"]["correct_direction"],
            r["metrics"]["median_absolute_error_semitones"],
            r["metrics"]["word_errors"],
            r["step"],
        ),
    )
    snapshot = run / "training" / f"voice-step-{best['step']:06d}.pt"
    old, new = [
        torch.load(p, map_location="cpu", weights_only=True) for p in (parent, snapshot)
    ]
    if (
        any(
            old[k] != new[k]
            for k in ("voice", "language", "lexicon", "timing_residual")
        )
        or old["weights"].keys() != new["weights"].keys()
    ):
        raise ValueError("Pronunciation or acoustic architecture changed")
    changed = [
        k for k, v in old["weights"].items() if not torch.equal(v, new["weights"][k])
    ]
    if not changed or any(
        not k.startswith(("phase.", "frame.", "acoustic.", "out.", "semantic."))
        for k in changed
    ):
        raise ValueError("An unexpected parameter changed")
    write_json(
        run / "selection.json",
        {
            "protocol_sha256": file_hash(PROTOCOL),
            "parent_sha256": parent_hash,
            "parent": base,
            "curve": curve,
            "eligible_steps": [r["step"] for r in eligible],
            "challenger": str(snapshot),
            "challenger_sha256": file_hash(snapshot),
            "selected_for_transfer": best["step"],
            "calibration_pass": bool(eligible),
            "changed_tensors": changed,
        },
    )


def listening_panel(run, parent, challenger):
    # Choose only from the codec control, without inspecting either renderer's scores.
    eligible = sorted(
        (r for r in parent["contrasts"] if r["qualified"]), key=lambda r: r["words"]
    )
    probes = [
        next(r["words"] for r in eligible if r["target"] * sign > 0) for sign in (1, -1)
    ]
    order = ["parent", "challenger"]
    random.Random(371).shuffle(order)
    reports = {"parent": parent, "challenger": challenger}
    dest = run / "listen"
    key = []
    with TemporaryDirectory(dir=run) as tmp:
        tmp = Path(tmp)
        staged = tmp / "listen"
        staged.mkdir()
        for i, words in enumerate(probes, 1):
            for letter, condition in zip("AB", order, strict=True):
                report = reports[condition]
                index = {r["text"]: r for r in report["audio"]}
                rows = [index[words + mark] for mark in ".?"]
                waves = []
                for r in rows:
                    p = run / ("development-" + condition) / r["wav"]
                    if file_hash(p) != r["sha256"]:
                        raise ValueError(f"Changed listening source {p}")
                    waves.append(read_pcm(p))
                combined = tmp / "combined.wav"
                write_wav(combined, np.concatenate(waves))
                clip = staged / f"{i}{letter}.wav"
                gain = write_at_matched_level(combined, clip)
                key.append(
                    {
                        "clip": clip.name,
                        "words": words,
                        "condition": condition,
                        "voice_sha256": report["voice_sha256"],
                        "gain": gain,
                        "statement_question_sha256": [r["sha256"] for r in rows],
                        "sha256": file_hash(clip),
                    }
                )
            order.reverse()
        if dest.exists():
            if any(file_hash(dest / r["clip"]) != r["sha256"] for r in key):
                raise ValueError("Existing blind panel has different audio")
        else:
            staged.rename(dest)
    write_json(run / "listen-key.json", key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)
    sp = sub.add_parser("score")
    sp.add_argument("out", type=Path)
    sp.add_argument("voice", type=Path)
    sp.add_argument("panel", choices=("train", "calibration", "development"))
    sp.add_argument("controls", type=Path)
    sp.add_argument("--device", default="cuda")
    sel = sub.add_parser("select")
    sel.add_argument("run", type=Path)
    sel.add_argument("parent", type=Path)
    a = p.parse_args()
    if a.task == "score":
        score(a.out, a.voice, a.panel, a.controls, a.device)
    else:
        select(a.run, a.parent)
