"""Evaluate free-running speech at the registered acoustic contrast endpoints."""

import argparse
import hashlib
import math
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.phase_b.b1_speech.code.build import write_wav
from experiments.phase_b.b1_speech.code.score_crossed import load_transcriber
from src.admission import file_hash
from src.codec import FRAME

from .acoustic_code_review import PITCH, VOICE, listening, replay_selected_voice
from .carrier_review import render
from .clause_data import FOLDER
from .confirmation_data import DEV
from .confirmation_fit import (
    DESIGN,
    admitted,
    fixed_features,
    match_frames,
    reference_codes,
)
from .corpus import ROOT, WORK, write_json
from .depth_review import FACT_REFS, score_revision_values
from .listener_review import read
from .long_voice import evaluate
from .measure import abstains, edits, tokens
from .pitch_session import pitch_score
from .prosody_pairs import terminal_movement
from .short_fact_voice import NUMERIC_WORDS
from .voice import CODEC, Speaker, read_pcm
from .voice_phrase_coverage import scripts
from .voice_phrase_review import SPLIT, score_render
from .voice_report import aligned_error, spectrum

ARMS = ("parent", "absolute", "contrast")


def endpoints(root):
    cfg = read(DESIGN)
    step = cfg["steps"]
    paths = {"parent": Path(cfg["parent"])}
    for arm in ARMS[1:]:
        paths[arm] = root / arm / "training" / f"voice-step-{step:06d}.pt"
    return cfg, paths


@torch.inference_mode()
def inspect_quantization(root, device):
    """Follow held-out terminal contrasts through Mimi's discrete code selection."""
    cfg, paths = endpoints(root)
    parent = Speaker(paths["parent"], device)
    speakers = {k: Speaker(paths[k], device, codec=parent.codec) for k in ARMS[1:]}
    speakers["parent"] = parent
    q = parent.codec.model.quantizer.rvq_rest
    books = torch.stack([layer.embedding for layer in q.vq.layers[: q.n_q]])
    folder, rows = admitted(DEV)
    totals = {k: {"projected_l1": 0.0, "quantized_l1": 0.0} for k in ARMS}
    normalizer = 0.0
    for statement, question in zip(rows[::2], rows[1::2], strict=True):
        feats = [
            fixed_features(parent, r, reference_codes(parent.codec, folder, r), books)
            for r in (statement, question)
        ]
        a, b = feats
        last = math.ceil(a["duration"][:-2].sum() * 600 / FRAME - 0.5) - 1
        ix = np.arange(last - cfg["terminal_frames"] + 1, last + 1)
        jx = match_frames(ix, a["duration"], b["duration"], len(b["z"]))
        target = b["target"][jx] - a["target"][ix]
        normalizer += float(target.abs().sum())
        for k, speaker in speakers.items():
            values = []
            for f, idx in zip(feats, (ix, jx), strict=True):
                p = f["base"] + speaker.model.acoustic_residual(f["z"].T[None])[0].T
                projected = p[idx]
                ids = q.vq.encode(projected.T.contiguous()[None], n_q=len(books))[:, 0]
                hard = books[torch.arange(len(books), device=device)[:, None], ids].sum(
                    0
                )
                values.append((projected, hard))
            for j, metric in enumerate(("projected_l1", "quantized_l1")):
                totals[k][metric] += float(
                    (values[1][j] - values[0][j] - target).abs().sum()
                )
    write_json(
        root / "heldout-codes.json",
        {
            "weights": {k: file_hash(p) for k, p in paths.items()},
            "manifest": file_hash(folder / "manifest.json"),
            "pairs": len(rows) // 2,
            "terminal_frames_per_pair": cfg["terminal_frames"],
            "error_relative_to_reference_contrast": {
                k: {metric: v / normalizer for metric, v in scores.items()}
                for k, scores in totals.items()
            },
        },
    )


@torch.inference_mode()
def new_utterances(dest, weight, device, control):
    folder, rows = admitted(DEV)
    receipt = {
        "manifest": file_hash(folder / "manifest.json"),
        "voice": file_hash(weight),
        "codec": file_hash(CODEC),
    }
    if dest.exists():
        report = read(dest / "report.json")
        if report["inputs"] != receipt:
            raise ValueError("Cached audio has different inputs")
        return report
    speaker = Speaker(weight, device)
    asr = load_transcriber(WORK.parent / "whisper-small.en", device)
    parent_rows = {r["text"]: r for r in control["rows"]} if control else {}
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / "speech"
        out.mkdir()
        samples = []
        for r in rows:
            text = r["text"]
            if speaker.phones(text) != r["phones"]:
                raise ValueError("Phone sequence differs from admitted recording")
            codes = speaker.prepare(text)
            first = hashlib.sha256(
                codes[0, 0].contiguous().cpu().numpy().tobytes()
            ).hexdigest()
            pcm = torch.cat(list(speaker.decode(codes))).numpy()
            wav = out / r["wav"]
            write_wav(wav, pcm)
            heard = asr(wav)
            words = tokens(text)
            if control:
                ctl = parent_rows[text]
                if (
                    first != ctl["first"]
                    or receipt["manifest"] != control["inputs"]["manifest"]
                    or receipt["codec"] != control["inputs"]["codec"]
                ):
                    raise ValueError("Timing, first stream, corpus or codec changed")
            else:
                ref = reference_codes(speaker.codec, folder, r)
                ctl = {
                    "clean": terminal_movement(read_pcm(folder / r["wav"])),
                    "codec": terminal_movement(
                        torch.cat(
                            list(speaker.decode(ref.T[None].contiguous()))
                        ).numpy()
                    ),
                }
            samples.append(
                {
                    "text": text,
                    "first": first,
                    "clean": ctl["clean"],
                    "codec": ctl["codec"],
                    "pred": terminal_movement(pcm),
                    "heard": heard,
                    "errors": edits(words, tokens(heard)),
                    "word_count": len(words),
                    "wav": wav.name,
                    "sha256": file_hash(wav),
                }
            )
        contrasts = []
        for a, b in zip(samples[::2], samples[1::2], strict=True):
            if a["text"][:-1] + "?" != b["text"]:
                raise ValueError("Misordered question and statement")
            diff = {
                k: b[k] - a[k] if a[k] is not None and b[k] is not None else None
                for k in ("clean", "codec", "pred")
            }
            clean, codec = diff["clean"], diff["codec"]
            good = (
                clean is not None
                and codec is not None
                and min(abs(clean), abs(codec)) >= 1
                and clean * codec > 0
            )
            contrasts.append({"words": a["text"][:-1], "qualified": good, **diff})
        subset = [r for r in contrasts if r["qualified"]]
        measured = [r for r in subset if r["pred"] is not None]
        scores = {
            "pairs": len(contrasts),
            "qualified": len(subset),
            "measured": len(measured),
            "rise": sum(r["codec"] > 0 for r in subset),
            "fall": sum(r["codec"] < 0 for r in subset),
            "rise_correct": sum(r["codec"] > 0 and r["pred"] > 0 for r in measured),
            "fall_correct": sum(r["codec"] < 0 and r["pred"] < 0 for r in measured),
            "median_abs_semitones": median(
                abs(r["codec"] - r["pred"]) for r in measured
            )
            if measured
            else None,
            "utterances": len(samples),
            "exact": sum(r["errors"] == 0 for r in samples),
            "wer": sum(r["errors"] for r in samples)
            / sum(r["word_count"] for r in samples),
        }
        scores["correct"] = scores["rise_correct"] + scores["fall_correct"]
        report = {
            "inputs": receipt,
            "scores": scores,
            "pairs": contrasts,
            "rows": samples,
        }
        write_json(out / "report.json", report)
        out.rename(dest)
        return report


def check_arm(root, arm, device):
    cfg, paths = endpoints(root)
    parent = paths["parent"]
    if file_hash(parent) != cfg["sha256"]:
        raise ValueError("Wrong expanded voice")
    weight = paths[arm]
    run = root / arm
    run.mkdir(exist_ok=True, parents=True)
    parent_run = parent.parents[1]
    if arm != "parent":
        fit = read(run / "training/fit.json")
        if (
            fit["step"],
            fit["settings"]["design"],
            fit["settings"]["arm"],
            fit["settings"]["parent"],
        ) != (cfg["steps"], file_hash(DESIGN), arm, file_hash(parent)):
            raise ValueError("Incomplete or mismatched training run")
        old, new = [
            torch.load(p, map_location="cpu", weights_only=True)["weights"]
            for p in (parent, weight)
        ]
        changed = [k for k in old if not torch.equal(old[k], new[k])]
        if (
            not changed
            or old.keys() != new.keys()
            or any(not k.startswith("acoustic_residual.") for k in changed)
        ):
            raise ValueError("Unexpected changed weights")
    control = read(root / "parent/fresh/report.json") if arm != "parent" else None
    fresh = new_utterances(run / "fresh", weight, device, control)
    with (run / "assessment.log").open("a") as log:
        scored_run = parent_run if arm == "parent" else run
        step = 12000 if arm == "parent" else cfg["steps"]
        folder = scored_run / ("expanded" if arm == "parent" else "longer-phrases")
        refs = parent_run / "active"
        render(folder, weight, "phrase-coverage", refs, device, log)
        transfer = score_render(folder, weight, scripts()[SPLIT], refs)["candidate"][
            "all"
        ]
        familiar = evaluate(scored_run, step, FACT_REFS, device, log, FOLDER)
        old_pitch = pitch_score(
            scored_run / "development-pitch",
            weight,
            "development",
            VOICE / "pitch-confirmations/report.json",
            device,
            log,
        )["metrics"]
    write_json(
        run / "scores.json",
        {
            "weight": file_hash(weight),
            "fresh": fresh["scores"],
            "trace_sha256": file_hash(run / "fresh/report.json"),
            "familiar": familiar,
            "phrases": transfer,
            "legacy_pitch": old_pitch,
        },
    )


def matched_detail(root, scores, paths):
    directions, numbers, anchors = {}, {}, {}
    probe = "I can check the room number."
    codec_dir = PITCH.parent / "reference-audio"
    ref = next(
        r["codec"]
        for r in read(codec_dir / "development-transcripts.json")
        if r["text"] == probe
    )
    for arm in ARMS:
        run = root / arm
        report = read(run / "fresh/report.json")
        if (
            file_hash(run / "fresh/report.json") != scores[arm]["trace_sha256"]
            or file_hash(paths[arm]) != scores[arm]["weight"]
        ):
            raise ValueError("Changed endpoint or transfer report")
        directions[arm] = {
            r["words"]: r["pred"] is not None and r["pred"] * r["codec"] > 0
            for r in report["pairs"]
            if r["qualified"]
        }
        numeric = []
        for r in report["rows"]:
            wanted = [t for t in tokens(r["text"]) if t in NUMERIC_WORDS]
            if wanted:
                numeric.append(
                    wanted == [t for t in tokens(r["heard"]) if t in NUMERIC_WORDS]
                )
            if file_hash(run / "fresh" / r["wav"]) != r["sha256"]:
                raise ValueError("Changed development waveform")
        numbers[arm] = {"correct": sum(numeric), "total": len(numeric)}
        source = paths[arm].parents[1]
        step = scores[arm]["familiar"]["step"]
        folder = source / f"dev-{step:06d}"
        room = next(
            r["conditions"]
            for r in read(folder / "report.json")["phrases"]
            if r["text"] == "Please use room three eight six."
        )
        pitch_dir = source / "development-pitch"
        r = next(
            r for r in read(pitch_dir / "report.json")["audio"] if r["text"] == probe
        )
        reference_file = codec_dir / ("development-" + r["wav"])
        if (
            file_hash(reference_file) != ref["sha256"]
            or file_hash(pitch_dir / r["wav"]) != r["sha256"]
        ):
            raise ValueError("Changed texture probe")
        anchors[arm] = {
            "room_386_transcript": room["generated"]["transcript"],
            "room_number_sentence_transcript": r["transcript"],
            "room_number_sentence_aligned_mel_db": aligned_error(
                spectrum(reference_file), spectrum(pitch_dir / r["wav"])
            ),
        }
    effects = {}
    for arm in ARMS[:2]:
        if directions[arm].keys() != directions["contrast"].keys():
            raise ValueError("Mismatched qualified pairs")
        effects[arm] = {
            "contrast_gained": sum(
                v and not directions[arm][k] for k, v in directions["contrast"].items()
            ),
            "contrast_lost": sum(
                not v and directions[arm][k] for k, v in directions["contrast"].items()
            ),
        }
    return {
        "new_spoken_room_values": numbers,
        "paired_direction_changes": effects,
        "previously_listened_lines": anchors,
    }


def replay_and_listen(run, weight, step, device):
    with (run / "assessment.log").open("a") as log:
        replay = replay_selected_voice(run, step, file_hash(weight), device, log)
    values = score_revision_values({"contrast": run}, "contrast", replay)
    counts = replay["challenger"]["scores"]
    audible = {
        "both_sentences": counts["both_versions_spoken_correct"],
        "both_values": values["contrast"]["both_values_correct"],
        "empty": counts["empty"]["spoken_correct"],
    }
    eligible = (
        audible["both_sentences"] >= 83
        and audible["both_values"] >= 84
        and audible["empty"] == 90
    )
    if eligible:
        listening(
            run,
            read(PITCH / "report.json"),
            read(run / "development-pitch/report.json"),
            read(VOICE / "dev-facts/report.json"),
            read(run / f"dev-{step:06d}/report.json"),
            step,
            seed=file_hash(weight),
        )
    return {
        "counts": audible,
        "trace_sha256": replay["trace_sha256"],
        "eligible_for_listening": eligible,
        "listening_key": file_hash(run / "listen-key.json") if eligible else None,
    }


def compare(root, device):
    scores = {k: read(root / k / "scores.json") for k in ARMS}
    fit = {k: read(root / k / "training/fit.json") for k in ARMS[1:]}
    settings = [
        {k: v for k, v in r["settings"].items() if k != "arm"} for r in fit.values()
    ]
    if settings[0] != settings[1]:
        raise ValueError("Training inputs differ between arms")
    cfg, paths = endpoints(root)
    detail = matched_detail(root, scores, paths)
    codes = read(root / "heldout-codes.json")
    if (
        codes["weights"] != {k: file_hash(p) for k, p in paths.items()}
        or codes["manifest"]
        != read(root / "parent/fresh/report.json")["inputs"]["manifest"]
    ):
        raise ValueError("Code audit and waveform endpoints differ")
    c = scores["contrast"]
    fresh = c["fresh"]
    criteria = {
        "legacy_pitch": c["legacy_pitch"]["qualified"] == 12
        and c["legacy_pitch"]["correct_direction"] >= 6,
        "fresh_pitch": fresh["correct"]
        > max(scores[k]["fresh"]["correct"] for k in ARMS[:2])
        and fresh["measured"] == fresh["qualified"]
        and min(fresh["rise"], fresh["fall"]) > 0,
        "factual_sentences": c["phrases"]["exact_sentences"] >= 73,
        "factual_values": c["phrases"]["exact_values"] >= 95,
        "familiar": c["familiar"]["exact"] >= 49,
        "abstention": abstains(c["familiar"]["abstention_transcript"]),
    }
    write_json(
        ROOT / "results/confirmation-contours.json",
        {
            "design": file_hash(DESIGN),
            "scores": scores,
            "training": fit,
            "matched_audio": detail,
            "heldout_codes": codes,
            "replay_criteria": criteria,
            "eligible_for_replay": all(criteria.values()),
            "replay": replay_and_listen(
                root / "contrast", paths["contrast"], cfg["steps"], device
            )
            if all(criteria.values())
            else None,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=(*ARMS, "compare", "codes"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.arm == "compare":
        compare(a.root, a.device)
    elif a.arm == "codes":
        inspect_quantization(a.root, a.device)
    else:
        check_arm(a.root, a.arm, a.device)
