"""Select a residual-code voice on calibration and score its own audio on development."""

import argparse
import fcntl
import json
import random
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch

from src.admission import file_hash
from src.codec import FRAME
from src.evidence import asset_dir

from .acoustic_code_fit import MILESTONES, PREDICTED_PREFIX_PROTOCOL, PROTOCOL, STEPS
from .admission import verify_rows
from .clause_data import FOLDER
from .codebook_texture import aligned_conditions, reference_stream
from .corpus import ROOT, WORK, write_json
from .listener_review import matched_replay
from .long_voice import clause_evaluation, command, evaluate
from .measure import abstains
from .pitch_session import pitch_score
from .voice import CODEC, Speaker, read_pcm
from .voice_comparison import write_at_matched_level
from .voice_report import aligned_error, spectrum

BASE = Path("models/weights/receptionist-candidate-05/voice.pt")
CLAUSES = Path("runs/receptionist-voice-clauses-01")
VOICE = Path("runs/receptionist-candidate-03")
PITCH = Path("runs/receptionist-pitch-fit-01/development-parent")


def read(path):
    return json.loads(path.read_text())


def calibrate(out, step, device, log):
    weight = out / "training" / f"voice-step-{step:06d}.pt"
    base = read(CLAUSES / "clauses-009000/report.json")
    scores = clause_evaluation(
        out / f"clauses-{step:06d}", weight, device, log, CLAUSES / "clauses-parent"
    )
    child = read(out / f"clauses-{step:06d}/report.json")
    if (child["references_sha256"], child["codec_sha256"]) != (
        base["references_sha256"],
        base["codec_sha256"],
    ) or base["voice_sha256"] != file_hash(BASE):
        raise ValueError("Calibration references or parent weights disagree")
    prior = base["scores"]["candidate"]
    return {
        "step": step,
        "voice_sha256": file_hash(weight),
        **scores,
        "eligible": scores["median_aligned_mel_db"] < prior["median_aligned_mel_db"]
        and scores["wer"] <= prior["wer"],
    }


@torch.inference_mode()
def verify_codes(weight, texts, device):
    old, new = [
        torch.load(p, map_location="cpu", weights_only=True) for p in (BASE, weight)
    ]
    if {k for k in new["weights"] if not k.startswith("acoustic_residual.")} != set(
        old["weights"]
    ):
        raise ValueError("Unexpected renderer architecture")
    if any(not torch.equal(v, new["weights"][k]) for k, v in old["weights"].items()):
        raise ValueError("A frozen parent weight changed")
    if any(
        old[k] != new[k] for k in ("lexicon", "voice", "language", "timing_residual")
    ):
        raise ValueError("Changed pronunciation, speaker or language")
    parent = Speaker(BASE, device)
    model = Speaker(weight, device, codec=parent.codec)
    changed, total = 0, 0
    for text in texts:
        a, b = parent.prepare(text), model.prepare(text)
        if a.shape != b.shape or not torch.equal(a[:, 0], b[:, 0]):
            raise ValueError(f"Timing or codebook 0 changed for {text}")
        changed += (a[:, 1:] != b[:, 1:]).sum().item()
        total += a[:, 1:].numel()
    return {
        "utterances": len(texts),
        "first_code_and_lengths_identical": True,
        "changed_acoustic_ids": changed,
        "total_acoustic_ids": total,
    }


def listening(
    out,
    old_pitch,
    new_pitch,
    old_facts,
    new_facts,
    step,
    *,
    seed=8416,
    extra_probe=None,
):
    text = "I can check the room number."
    room = "Please use room three eight six."

    def pitch_row(report):
        return next(r for r in report["audio"] if r["text"] == text)

    def fact_row(report):
        return next(
            r["conditions"]["generated"] for r in report["phrases"] if r["text"] == room
        )

    probes = [
        (
            text,
            (PITCH, pitch_row(old_pitch)),
            (out / "development-pitch", pitch_row(new_pitch)),
        ),
        (
            room,
            (VOICE / "dev-facts", fact_row(old_facts)),
            (out / f"dev-{step:06d}", fact_row(new_facts)),
        ),
    ]
    if extra_probe is not None:
        probes.append(extra_probe)
    blind_comparison(
        out, probes, old_pitch["voice_sha256"], new_pitch["voice_sha256"], seed
    )


def blind_comparison(out, probes, old_sha256, new_sha256, seed):
    order = ["parent", "challenger"]
    random.Random(seed).shuffle(order)
    key = []
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / "listen"
        staged.mkdir()
        for i, (words, base, child) in enumerate(probes, 1):
            for letter, mode in zip("AB", order, strict=True):
                folder, row = base if mode == "parent" else child
                wav = folder / row["wav"]
                if file_hash(wav) != row["sha256"]:
                    raise ValueError("Changed free-running utterance")
                dst = staged / f"{i}{letter}.wav"
                gain = write_at_matched_level(wav, dst)
                key.append(
                    {
                        "clip": dst.name,
                        "text": words,
                        "condition": mode,
                        "voice_sha256": old_sha256 if mode == "parent" else new_sha256,
                        "source_sha256": row["sha256"],
                        "sha256": file_hash(dst),
                        "gain": gain,
                    }
                )
            order.reverse()
        dest = out / "listen"
        if dest.exists():
            if any(file_hash(dest / r["clip"]) != r["sha256"] for r in key):
                raise ValueError("Existing listening panel differs")
        else:
            staged.rename(dest)
    write_json(out / "listen-key.json", key)


def confirmation_spectra(out, old, new):
    controls = PITCH.parent / "reference-audio"
    reference = read(controls / "report.json")["panels"]["development"]
    transcripts = controls / "development-transcripts.json"
    if (
        reference["manifest_sha256"] != old["manifest_sha256"]
        or file_hash(transcripts) != reference["transcripts_sha256"]
    ):
        raise ValueError("Pitch recordings disagree with the codec controls")
    hashes = {r["text"]: r["codec"]["sha256"] for r in read(transcripts)}
    rows = []
    for a, b in zip(old["audio"], new["audio"], strict=True):
        if (a["text"], a["wav"]) != (b["text"], b["wav"]):
            raise ValueError("Pitch spectrum comparison requires matching texts")
        ctrl = controls / ("development-" + a["wav"])
        if file_hash(ctrl) != hashes[a["text"]]:
            raise ValueError("Changed pitch codec waveform")
        truth = spectrum(ctrl)
        row = {"text": a["text"]}
        for condition, rec, folder in (
            ("parent", a, PITCH),
            ("challenger", b, out / "development-pitch"),
        ):
            path = folder / rec["wav"]
            if file_hash(path) != rec["sha256"]:
                raise ValueError(f"Changed free-running audio {path}")
            row[condition] = aligned_error(spectrum(path), truth)
        rows.append(row)
    write_json(out / "confirmation-spectrum.json", rows)
    return {
        "utterances": len(rows),
        "median_aligned_mel_db": {
            k: median(r[k] for r in rows) for k in ("parent", "challenger")
        },
        "original_rough_line": next(
            r for r in rows if r["text"] == "I can check the room number."
        ),
        "paired_trace_sha256": file_hash(out / "confirmation-spectrum.json"),
    }


def review(out, device, log, *, predicted_prefix=False):
    training = read(out / "training/fit.json")
    protocol = PREDICTED_PREFIX_PROTOCOL if predicted_prefix else PROTOCOL
    if (
        training["completed_steps"],
        training["protocol_sha256"],
        training["parent_sha256"],
    ) != (STEPS, file_hash(protocol), file_hash(BASE)):
        raise ValueError("Incomplete fit or incompatible parent or protocol")
    curve = [calibrate(out, s, device, log) for s in MILESTONES]
    eligible = [r for r in curve if r["eligible"]]
    selected = min(
        eligible or curve,
        key=lambda r: (r["median_aligned_mel_db"], r["wer"], r["step"]),
    )
    step = selected["step"]
    weight = out / "training" / f"voice-step-{step:06d}.pt"
    write_json(out / "selection.json", {"curve": curve, "selected": selected})
    facts = evaluate(
        out,
        step,
        Path("runs/receptionist-voice-dev-meridiem-parent"),
        device,
        log,
        FOLDER,
    )
    prior_fact = read(VOICE / "dev-facts/comparison.json")["runs"]["candidate"]
    prior_pitch = read(PITCH / "report.json")
    controls = VOICE / "pitch-confirmations/report.json"
    pitch = pitch_score(
        out / "development-pitch", weight, "development", controls, device, log
    )
    if (
        prior_fact["voice_sha256"] != file_hash(BASE)
        or prior_pitch["voice_sha256"] != file_hash(BASE)
        or any(
            pitch[k] != prior_pitch[k]
            for k in ("manifest_sha256", "codec_sha256", "controls_sha256")
        )
    ):
        raise ValueError("Development panels or baseline weights differ")
    a, b = prior_pitch["metrics"], pitch["metrics"]
    old_facts = read(VOICE / "dev-facts/report.json")
    new_facts = read(out / f"dev-{step:06d}/report.json")
    if old_facts["reference_manifest"] != new_facts["reference_manifest"]:
        raise ValueError("Different factual phrases")
    texts = sorted(
        {r["text"] for r in pitch["audio"]} | {r["text"] for r in new_facts["phrases"]}
    )
    invariant = verify_codes(weight, texts, device)
    gates = {
        "calibration": bool(eligible),
        "factual_spectrum": facts["median_aligned_mel_db"]
        < prior_fact["median_aligned_mel_db"],
        "factual_exact": facts["exact"] >= prior_fact["exact"],
        "abstention": abstains(facts["abstention_transcript"]),
        "confirmations_words": b["word_errors"] <= a["word_errors"],
        "confirmations_pitch": b["measurable"] == a["qualified"]
        and b["correct_direction"] >= a["correct_direction"],
    }
    comparison = {}
    if predicted_prefix:
        control_file = ROOT / "results/acoustic-code-fit-development.json"
        control = read(control_file)
        for key in (
            "parent_sha256",
            "codec_sha256",
            "manifests",
            "training_utterances",
            "seed",
            "trainable_parameters",
            "steps",
        ):
            if control["training"][key] != training[key]:
                raise ValueError(f"Training arms differ on {key}")
        if control["protocol_sha256"] != file_hash(PROTOCOL):
            raise ValueError("Reference-prefix control uses a different protocol")
        comparison = {
            "reference_prefix_report_sha256": file_hash(control_file),
            "reference_prefix_calibration": control["calibration_curve"],
            "reference_timed_acoustic_codes": acoustic_agreement(weight, device),
        }
        control_weight = (
            Path("runs/receptionist-acoustic-codes-01/training") / weight.name
        )
        control_hash = next(
            r["voice_sha256"] for r in control["calibration_curve"] if r["step"] == step
        )
        if file_hash(control_weight) != control_hash:
            raise ValueError("Mismatched checkpoint for equal-update prefix comparison")
        comparison["conditional_code_accuracy"] = conditional_code_accuracy(
            {
                "parent": BASE,
                "reference_prefix": control_weight,
                "predicted_prefix": weight,
            },
            device,
        )
    blind_hash = None
    if not predicted_prefix or all(gates.values()):
        seed = selected["voice_sha256"] if predicted_prefix else 8416
        listening(out, prior_pitch, pitch, old_facts, new_facts, step, seed=seed)
        blind_hash = file_hash(out / "listen-key.json")
    name = "predicted-prefix-fit" if predicted_prefix else "acoustic-code-fit"
    write_json(
        ROOT / f"results/{name}-development.json",
        {
            "parent_sha256": file_hash(BASE),
            "challenger_sha256": file_hash(weight),
            "protocol_sha256": file_hash(protocol),
            "training": training,
            "calibration_parent": read(CLAUSES / "clauses-009000/report.json")[
                "scores"
            ]["candidate"],
            "calibration_curve": curve,
            "selected_step": step,
            "factual_parent": {
                k: prior_fact[k]
                for k in (
                    "exact",
                    "wer",
                    "median_aligned_mel_db",
                    "abstention_transcript",
                )
            },
            "factual_challenger": facts,
            "confirmations": {"parent": a, "challenger": b},
            "confirmation_spectra": confirmation_spectra(out, prior_pitch, pitch),
            "inference_check": invariant,
            "development_gates": gates,
            "passes_automatic_criteria": all(gates.values()),
            **comparison,
            "blind_key_sha256": blind_hash,
            "scope": "One English voice. All candidate evaluations use the renderer's own predicted timing and eight code IDs. Calibration uses 60 clauses, development uses 51 factual phrases, the trained abstention and 64 word-matched confirmation pairs. Human texture preference and sealed evaluation are separate decisions.",
        },
    )


@torch.inference_mode()
def conditional_code_accuracy(weights, device):
    root = WORK / FOLDER / "development"
    manifest = root / "manifest.json"
    rows = read(manifest)
    verify_rows("development", "target_voice", rows, speech_folder=FOLDER)
    data = torch.load(root / "codec.pt", map_location="cpu", weights_only=True)
    if data["manifest"] != file_hash(manifest) or [r["text"] for r in rows] != [
        r["text"] for r in data["samples"]
    ]:
        raise ValueError("Unexpected development acoustic vectors or ordering")
    scores = {}
    codec = None
    for name, weight in weights.items():
        speaker = Speaker(weight, device, codec=codec)
        codec = speaker.codec
        rvq = codec.model.quantizer.rvq_rest
        hits = torch.zeros(7, dtype=torch.long, device=device)
        total = 0
        for row, target in zip(rows, data["samples"], strict=True):
            phones = target["phones"].to(device)[None]
            dur = target["durations"].to(device)[None]
            if (
                row["phones"] != phones[0].tolist()
                or row["durations"] != dur[0].tolist()
            ):
                raise ValueError("Reference phones or timing changed")
            state, _, _ = speaker.model.timings(
                phones, torch.tensor([phones.size(1)], device=device)
            )
            n = (sum(row["durations"]) * 600 + FRAME - 1) // FRAME
            chosen = speaker.model.codes_from_timing(state, dur, codec)[:, 1:, :n]
            total += n
            reference = target["latent"][:n].T.contiguous().to(device)[None]
            residual = rvq.input_proj(reference)
            for k, layer in enumerate(rvq.vq.layers[:7]):
                best = layer.encode(residual)
                hits[k] += (chosen[:, k] == best).sum()
                residual = residual - layer.decode(chosen[:, k])
        scores[name] = {
            "voice_sha256": file_hash(weight),
            "frames_per_book": total,
            "correct_by_book": hits.tolist(),
            "overall": hits.sum().item() / (7 * total),
        }
    return {
        "utterances": len(rows),
        "manifest_sha256": data["manifest"],
        "scores": scores,
        "scope": "Reference timing, two renderer tail ticks excluded. At each acoustic book, score whether the chosen ID is the nearest centroid to the continuous teacher vector minus that model's preceding selected centroids. Each model therefore faces its own residuals. This diagnoses the training criterion and is separate from free-running waveform quality.",
    }


@torch.inference_mode()
def acoustic_agreement(weight, device):
    root = WORK / FOLDER / "development"
    manifest = root / "manifest.json"
    rows = read(manifest)
    verify_rows("development", "target_voice", rows, speech_folder=FOLDER)
    parent = Speaker(BASE, device)
    child = Speaker(weight, device, codec=parent.codec)
    hits = {
        name: torch.zeros(7, dtype=torch.long, device=device)
        for name in ("parent", "challenger")
    }
    energy = {name: 0.0 for name in hits}
    frames, target_energy = 0, 0.0
    decoder = parent.codec.model.quantizer.rvq_rest
    for r in rows:
        phones, durations = r["phones"], r["durations"]
        if parent.phones(r["text"]) != phones or child.phones(r["text"]) != phones:
            raise ValueError("Unexpected reference pronunciation")
        reference, _ = reference_stream(parent, read_pcm(root / r["wav"]))
        n = (sum(durations) * 600 + FRAME - 1) // FRAME
        frames += n
        ref = reference[:, 1:, :n].to(device)
        target = decoder.decode(ref)
        target_energy += target.square().sum().item()
        for name, speaker in (("parent", parent), ("challenger", child)):
            conditions = aligned_conditions(
                speaker, phones, durations, reference, device
            )
            codes = conditions["reference-timing"][:, 1:, :n]
            hits[name] += (codes == ref).sum(dim=(0, 2))
            energy[name] += (decoder.decode(codes) - target).square().sum().item()
    return {
        "utterances": len(rows),
        "frames_per_codebook": frames,
        "manifest_sha256": file_hash(manifest),
        "correct_ids_1_to_7": {name: x.tolist() for name, x in hits.items()},
        "overall_id_accuracy": {
            name: x.sum().item() / (7 * frames) for name, x in hits.items()
        },
        "relative_rms_acoustic_embedding_error": {
            name: (e / target_energy) ** 0.5 for name, e in energy.items()
        },
        "scope": "Same validated teacher phone durations for both voices. Reference tokens come from streaming the original waveform through Mimi. Counts cover the teacher utterance through its final duration, excluding the two added renderer tail ticks. ID matches measure agreement with one realization of the reference voice.",
    }


def render_voice_interventions(out, step, selected_sha256, device, log):
    weight = out / "training" / f"voice-step-{step:06d}.pt"
    parent = read(ROOT / "results/candidate-05-development.json")
    expected = {**parent["weights"], "voice": file_hash(weight)}
    if selected_sha256 != expected["voice"]:
        raise ValueError("Selected voice no longer matches the replay checkpoint")
    # Explicit component paths use the default local codec and text caches.
    # Verify those assets also match the active release.
    manifest = read(BASE.parent.parent.parent / "receptionist-candidate-05.json")
    for name, entry in manifest["files"].items():
        src = BASE.parent / name
        if name.startswith("bert/"):
            src = asset_dir() / src.name
        elif name.startswith("modernbert/"):
            src = WORK / "modernbert-base" / src.name
        elif name == "mimi.safetensors":
            src = CODEC
        if file_hash(src) != entry["sha256"]:
            raise ValueError(f"Unexpected baseline asset {name}")
    panel = "interventions"
    if not (out / panel).exists():
        with TemporaryDirectory(prefix="replay-", dir=out) as tmp:
            staged = Path(tmp) / panel
            args = [
                staged,
                "--panel",
                panel,
                "--recordings",
                90,
                "--speech-folder",
                FOLDER,
                "--reader-query",
                parent["reader_query"],
                "--device",
                device,
            ]
            for name in expected:
                args += [
                    "--" + name,
                    weight if name == "voice" else BASE.parent / (name + ".pt"),
                ]
            command("evaluate", args, log)
            staged.rename(out / panel)
    return parent, expected


def replay_selected_voice(out, step, selected_sha256, device, log):
    parent, expected = render_voice_interventions(
        out, step, selected_sha256, device, log
    )
    panel = "interventions"
    summary = matched_replay(
        Path("runs/receptionist-candidate-05"),
        out,
        panel,
        expected,
        parent,
        voice_only=True,
        isolated_folder=out / f"dev-{step:06d}",
    )
    return {
        "split": "development",
        "parent": parent["id"],
        "selected_step": step,
        "weights": expected,
        "parent_scores": parent["panels"][panel]["scores"],
        "challenger": summary,
        "trace_sha256": file_hash(out / panel / "traces.jsonl"),
        "scope": "90 synthetic English caller recordings, replayed across seven handbook conditions. Matched exact request audio, expected facts, source choices, spans and speech plans. This is an offline microphone replay.",
    }


def replay(out, device, log, *, predicted_prefix=False):
    protocol = PREDICTED_PREFIX_PROTOCOL if predicted_prefix else PROTOCOL
    if read(out / "training/fit.json")["protocol_sha256"] != file_hash(protocol):
        raise ValueError("Replay protocol and training run differ")
    selection = read(out / "selection.json")["selected"]
    step = selection["step"]
    weight = out / "training" / f"voice-step-{step:06d}.pt"
    summary = replay_selected_voice(out, step, selection["voice_sha256"], device, log)
    name = "predicted-prefix-replay" if predicted_prefix else "acoustic-code-replay"
    write_json(
        ROOT / f"results/{name}-development.json",
        {
            **summary,
            "reference_timed_acoustic_codes": acoustic_agreement(weight, device),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--calibration-step", choices=MILESTONES, type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--predicted-prefix", action="store_true")
    p.add_argument(
        "--replay",
        action="store_true",
        help="Replay the selected voice with the frozen listener and reader",
    )
    args = p.parse_args()
    with (
        (args.out / "review.lock").open("a") as lock,
        (args.out / "review.log").open("a", buffering=1) as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.replay:
            replay(args.out, args.device, log, predicted_prefix=args.predicted_prefix)
        elif args.calibration_step:
            calibrate(args.out, args.calibration_step, args.device, log)
        else:
            review(args.out, args.device, log, predicted_prefix=args.predicted_prefix)
