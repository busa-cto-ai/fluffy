"""Build and replay crossed voice and wording panels of the paired B1 task."""

import argparse
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.admission import Admission, file_hash
from src.codec import FRAME, MimiCodec
from src.replay import load_policy, replay_session

from .build import COLORS, SPLITS, answer_pairs, speech, ticks, write_wav
from .evaluate import listening_copy, write
from .phrasing_fit import BLOCK_CONFIRMATION, ONSET_CONFIRMATION
from .phrasing_fit import build as build_phrasing

EXPERIMENT = Path(__file__).resolve().parents[1]


def conditions(panel):
    if panel == "speaker-wording":
        for split, (voices, _) in SPLITS.items():
            other = "heldout" if split == "train" else "train"
            yield voices, SPLITS[other][1], "wording" if split == "train" else "speaker"
    elif panel == "statement-question":
        voices, familiar = SPLITS["train"]
        novel = SPLITS["heldout"][1]
        for statements, questions, changed in (
            (familiar, novel, "question"),
            (novel, familiar, "statement"),
        ):
            families = [
                (f"{sf}-ask-{qf}", statement, question)
                for (sf, statement, _), (qf, _, question) in zip(
                    statements, questions, strict=True
                )
            ]
            yield voices, families, changed
    else:
        raise ValueError(f"Unknown panel: {panel}")


def timed_statements(out):
    """Use the identical familiar question at a common tick across all four inputs."""
    data = EXPERIMENT / "data"
    roots = [data / "paired-v1/train", data / "statement-question"]
    manifests = [
        {
            r["session_id"]: r
            for r in map(json.loads, (root / "manifest.jsonl").read_text().splitlines())
        }
        for root in roots
    ]
    voices, familiar = SPLITS["train"]
    rows = []
    for voice in voices:
        for (family, _, question), (novel, _, _) in zip(
            familiar, SPLITS["heldout"][1], strict=True
        ):
            names = [f"{voice}-{family}", f"{voice}-{novel}-ask-{family}"]
            q = speech(voice, question)
            ends = [
                m[name + "-red"]["prompt_end_tick"]
                for m, name in zip(manifests, names, strict=True)
            ]
            common_end = max(ends) + 1
            for idx, (root, m, name) in enumerate(
                zip(roots, manifests, names, strict=True)
            ):
                for color in COLORS:
                    original = m[f"{name}-{color}"]
                    src = root / (original["user_wav"] if idx == 0 else original["wav"])
                    with wave.open(str(src)) as f:
                        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
                    if original["prompt_end_tick"] != ends[idx]:
                        raise ValueError(f"Mismatched question end for {src}")
                    onset = (ends[idx] - ticks(q)) * FRAME
                    if not np.array_equal(pcm[onset : onset + len(q)], q):
                        raise ValueError(f"Mismatched question waveform for {src}")
                    delay = common_end - ends[idx]
                    shifted = np.concatenate(
                        (pcm[:onset], np.zeros(delay * FRAME, dtype="<i2"), pcm[onset:])
                    )
                    session = f"{name}-aligned-{color}"
                    wav = f"{session}.wav"
                    write_wav(out / wav, shifted)
                    rows.append(
                        {
                            "session_id": session,
                            "wav": wav,
                            "language": "en",
                            "speaker": voice,
                            "family": original["family"],
                            "expected": color,
                            "prompt_end_tick": common_end,
                            "changed": "aligned-novel" if idx else "aligned-familiar",
                            "source_session": original["session_id"],
                            "added_gap_ticks": delay,
                            "question_start_tick": common_end - ticks(q),
                        }
                    )
    return rows


def crossed_statements(out, panel):
    rows = []
    for voices, families, changed in conditions(panel):
        for voice in voices:
            for family, color, pcm, _, _, _, end in answer_pairs(voice, families):
                name = f"{voice}-{family}-{color}"
                wav = f"{name}.wav"
                write_wav(out / wav, pcm)
                rows.append(
                    {
                        "session_id": name,
                        "wav": wav,
                        "language": "en",
                        "speaker": voice,
                        "family": family,
                        "expected": color,
                        "prompt_end_tick": end,
                        "changed": changed,
                    }
                )
    return rows


def build(out, panel):
    if panel == "block-confirmation":
        build_phrasing(out, train=False, reserved=BLOCK_CONFIRMATION, prefix="b1block")
        return
    if panel == "onset-confirmation":
        build_phrasing(out, train=False, reserved=ONSET_CONFIRMATION, prefix="b1onset")
        return
    if panel == "reserved-phrasing":
        build_phrasing(out, train=False)
        return
    out.mkdir(parents=True, exist_ok=False)
    rows = (
        timed_statements(out) if panel == "timing" else crossed_statements(out, panel)
    )
    (out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def render(checkpoint, out, device, panel, training_manifest=None):
    manifest = training_manifest or EXPERIMENT / "data" / panel / "manifest.jsonl"
    source = manifest.parent
    admission = Admission()
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    if training_manifest:
        for row in rows:
            admission.source(source, row, {"paired"}, {"train"})
        rows = [
            row | {"wav": row["user_wav"], "changed": "train-" + row["speaker"]}
            for row in rows
            if row["expected"] is not None
        ]
    else:
        for row in rows:
            admission.source(source, row, {"input"}, {"evaluation"})
    out.mkdir(parents=True, exist_ok=False)
    pack = out / "pack.json"
    write(pack, {"scope": "b1", "documents": []})
    admission.replay_context(pack, "", "")
    base = SimpleNamespace(
        checkpoint=checkpoint,
        device=device,
        role="",
        concepts="",
        pack=pack,
        revision_tick=[],
        no_tools=True,
        paced=False,
    )
    model = load_policy(base)
    codec = MimiCodec(device)
    cases = []
    for i, row in enumerate(rows):
        clip = out / f"clip-{i:03d}"
        clip.mkdir()
        opts = SimpleNamespace(**vars(base), input=source / row["wav"], out=clip)
        log = replay_session(opts, model, codec)
        interval = listening_copy(
            clip / "output.wav", clip / "listening.wav", log["voiced_ticks"]
        )
        cases.append(
            row
            | {
                "clip": clip.name,
                "voiced_ticks": log["voiced_ticks"],
                "listening_sample_interval": interval,
                "listening_sha256": file_hash(clip / "listening.wav"),
            }
        )
    write(
        out / "panel.json",
        {
            "checkpoint_sha256": file_hash(checkpoint),
            "manifest_sha256": file_hash(manifest),
            "cases": cases,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("build").add_argument("--out", type=Path, required=True)
    replay = subs.add_parser("render")
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument("--checkpoint", type=Path, required=True)
    replay.add_argument("--device", default="cuda")
    replay.add_argument(
        "--training-manifest",
        type=Path,
        help="Replay answer pairs from an admitted training manifest",
    )
    for sub in subs.choices.values():
        sub.add_argument(
            "--panel",
            choices=(
                "speaker-wording",
                "statement-question",
                "timing",
                "reserved-phrasing",
                "onset-confirmation",
                "block-confirmation",
            ),
            default="speaker-wording",
        )
    args = parser.parse_args()
    if args.action == "build":
        build(args.out, args.panel)
    else:
        render(
            args.checkpoint, args.out, args.device, args.panel, args.training_manifest
        )
