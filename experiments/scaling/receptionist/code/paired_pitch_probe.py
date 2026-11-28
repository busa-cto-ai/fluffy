"""Separate timing and Mimi code-group effects on the 12 qualified development contrasts."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from src.admission import file_hash
from src.codec import FRAME

from .acoustic_code_review import VOICE
from .codebook_texture import aligned_conditions, reference_stream
from .corpus import ROOT, write_json
from .listener_review import read
from .pitch_review import stimuli
from .prosody_pairs import terminal_movement
from .teacher import VOICE as STYLE
from .teacher import aligned_voice
from .voice import CODEC, Speaker, read_pcm


@torch.inference_mode()
def audit(run, device, *, endpoint=None):
    sel = read(run / "selection.json") if endpoint is None else None
    step = sel["selected_step"] if sel else endpoint
    w = run / "training" / f"voice-step-{step:06d}.pt"
    score = read(run / "development-pitch/report.json")
    if file_hash(w) != score["voice_sha256"] or (
        sel is not None and score["voice_sha256"] != sel["voice_sha256"]
    ):
        raise ValueError("Pitch panel refers to a different voice")
    rows, pairs, manifest = stimuli(
        "development", VOICE / "pitch-confirmations/report.json"
    )
    if score["manifest_sha256"] != file_hash(manifest) or score[
        "codec_sha256"
    ] != file_hash(CODEC):
        raise ValueError("Reference panel changed")
    speaker = Speaker(w, device)
    session, teacher = aligned_voice()
    style = teacher.get_voice_style(STYLE)
    estimates = {}
    details = []
    folder = run / "pitch-substitutions"
    folder.mkdir(exist_ok=True)
    free = {r["text"]: r for r in score["audio"]}
    for r in rows:
        words = r["text"][:-1]
        if not pairs[words][1]:
            continue
        raw = manifest.parent / r["wav"]
        pcm = read_pcm(raw)
        ids = r["phones"]
        if file_hash(raw) != r["sha256"] or ids != speaker.phones(r["text"]):
            raise ValueError("Reference audio or phone sequence changed")
        signal, duration = session.run(
            None,
            {
                "tokens": np.array([ids], dtype=np.int64),
                "style": style[len(ids) - 2],
                "speed": np.array([1.0], dtype=np.float32),
            },
        )
        expected = np.rint(np.clip(signal.flatten(), -1, 1) * 32767).astype("<i2")
        if len(expected) != 600 * duration.sum() or not np.array_equal(
            np.pad(expected, (0, 12000)), pcm
        ):
            raise ValueError("Recovered durations do not match the exact PCM")
        ref, stream = reference_stream(speaker, pcm)
        variants = aligned_conditions(speaker, ids, duration.flatten(), ref, device)
        predicted = variants["reference-timing"]
        reference = variants["reference-seven"]
        variants["reference-1-2"] = torch.cat((reference[:, :3], predicted[:, 3:]), 1)
        variants["reference-3-7"] = torch.cat((predicted[:, :3], reference[:, 3:]), 1)
        source = free[r["text"]]
        if file_hash(run / "development-pitch" / source["wav"]) != source["sha256"]:
            raise ValueError("Free-running audio changed")
        outputs = {
            "free": {
                "sha256": source["sha256"],
                "movement": source["terminal_movement"],
            }
        }
        for mode, codes in variants.items():
            sound = torch.cat(list(speaker.decode(codes))).numpy()
            n = codes.size(-1) * FRAME
            if mode == "all-reference" and sound[:n].tobytes() != stream[: 2 * n]:
                raise ValueError(
                    "Reference code sequence differs from streaming decode"
                )
            path = folder / (mode + "-" + r["wav"])
            write_wav(path, sound)
            outputs[mode] = {
                "sha256": file_hash(path),
                "movement": terminal_movement(sound),
            }
        estimates[r["text"]] = outputs
        details.append(
            {"text": r["text"], "reference": r["sha256"], "outputs": outputs}
        )
    counts = {}
    for mode in (
        "free",
        "reference-timing",
        "reference-first",
        "reference-seven",
        "reference-1-2",
        "reference-3-7",
        "all-reference",
    ):
        measured = []
        for words, (target, qualified) in pairs.items():
            if qualified:
                q, s = [estimates[words + m][mode]["movement"] for m in ("?", ".")]
                if q is not None and s is not None:
                    measured.append((q - s, target))
        counts[mode] = {
            "measurable": len(measured),
            "correct_direction": sum(a * b > 0 for a, b in measured),
            "median_absolute_error_semitones": median(abs(a - b) for a, b in measured)
            if measured
            else None,
        }
    if counts["free"]["correct_direction"] != score["metrics"]["correct_direction"]:
        raise ValueError("Free-running control disagrees with the selected panel")
    write_json(
        ROOT / "results/paired-carrier-pitch-audit.json"
        if sel is not None
        else folder / "report.json",
        {
            "scope": "Post-selection diagnostic on 12 qualified statement/question pairs. All aligned variants share recovered reference durations. Reference-1-2 and reference-3-7 each replace only the named subset of the seven acoustic books. The target is the full streaming codec reconstruction. The all-reference variant uses reference codes through the aligned output length.",
            "voice_sha256": file_hash(w),
            "codec_sha256": file_hash(CODEC),
            "counts": counts,
            "audio": details,
        },
    )


def compare_endpoints(run, step):
    reports = {}
    shared = None
    for name, path in (("control", run / "control-endpoint"), ("expanded", run)):
        source = path / "pitch-substitutions/report.json"
        report = read(source)
        if report["voice_sha256"] != file_hash(
            path / "training" / f"voice-step-{step:06d}.pt"
        ):
            raise ValueError("Substitution report refers to a different voice")
        identity = (
            report["codec_sha256"],
            [(r["text"], r["reference"]) for r in report["audio"]],
        )
        if len(identity[1]) != 24 or (shared is not None and identity != shared):
            raise ValueError("Endpoint controls differ")
        shared = identity
        reports[name] = {
            "weight": report["voice_sha256"],
            "trace": file_hash(source),
            "counts": report["counts"],
        }
    write_json(
        ROOT / "results/voice-phrase-pitch-interventions.json",
        {
            "scope": "Post-training comparison on 12 previously qualified question/statement pairs, with the frozen codec and the same reference timings and recordings. Code substitutions are diagnostic only.",
            "scorer": file_hash(Path(__file__)),
            "arms": reports,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--compare-endpoints",
        action="store_true",
        help="Compare the two completed fixed-endpoint substitution reports.",
    )
    p.add_argument(
        "--endpoint",
        type=int,
        help="Audit a fixed snapshot scored by this run's development pitch panel.",
    )
    a = p.parse_args()
    if a.compare_endpoints:
        if a.endpoint is None:
            p.error("--compare-endpoints requires --endpoint")
        compare_endpoints(a.run, a.endpoint)
    else:
        audit(a.run, a.device, endpoint=a.endpoint)
