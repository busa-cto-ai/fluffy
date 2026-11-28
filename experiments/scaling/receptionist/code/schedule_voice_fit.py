"""Fit the same renderer on the same clock pairs recorded separately or in a single utterance."""

import argparse
import fcntl
import hashlib
import math
import random
from pathlib import Path

import torch

from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .admission import verify_rows
from .clause_data import FOLDER
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .schedule_voice_data import pairs, script
from .teacher import phone_ids
from .voice import AcousticRenderer, objectives, prepare_batch, read_pcm
from .voice_text import UNKNOWN, reply
from .weekday_states import load

STEPS = 5000
SEED = 7307


def admitted(split, lexicon):
    root = WORK / FOLDER / (split + "-schedule-voice")
    rows = read(root / "manifest.json")
    verify_rows(root.name, "target_voice", rows, speech_folder=FOLDER)
    if [script(pair) for pair in pairs(split)] != [r["text"] for r in rows]:
        raise ValueError("Unexpected schedule scripts")
    for r in rows:
        if (
            r["phones"] != phone_ids(r["text"], lexicon)
            or len(r["durations"]) != len(r["phones"])
            or min(r["durations"]) <= 0
        ):
            raise ValueError("Misaligned schedule phones")
    return root, rows


@torch.inference_mode()
def prepare(run, device):
    parent = load(BASE / "voice.pt")
    root, rows = admitted("train", parent["lexicon"])
    media = BASE / "mimi.safetensors"
    path = run / "training-bank.pt"
    provenance = {
        "manifest": file_hash(root / "manifest.json"),
        "codec": file_hash(media),
    }
    if path.exists():
        if load(path)["provenance"] != provenance:
            raise ValueError("Changed training inputs")
        return
    codec = MimiCodec(device, weights=media).model.eval()
    samples = []
    for row in rows:
        pcm = read_pcm(root / row["wav"])
        length = sum(row["durations"]) * 600
        if len(pcm) != length + 12000 or pcm[-12000:].any():
            raise ValueError(
                "Waveform does not include the complete reference and its silent tail"
            )
        frames = math.ceil(length / FRAME) + 2
        wave = (
            torch.tensor(pcm[: frames * FRAME], dtype=torch.float32, device=device)[
                None, None
            ]
            / 32768
        )
        raw = codec.encode_to_latent(wave, quantize=False)
        codes = codec.quantizer.encode(raw)
        if raw.size(-1) != frames or codes.shape != (1, 8, frames):
            raise ValueError("Unexpected Mimi tensor shape")
        samples.append(
            {
                "text": row["text"],
                "phones": torch.tensor(row["phones"]),
                "durations": torch.tensor(row["durations"]),
                "latent": raw[0].T.float().cpu(),
                "codes": codes[0].T.cpu(),
            }
        )
    atomic_save({"samples": samples, "provenance": provenance}, path)


def fit(run, arm, device):
    original = BASE / "voice.pt"
    parent = load(original)
    if (
        file_hash(original)
        != read(ROOT / "results/voice-review-05.json")["parent_sha256"]
    ):
        raise ValueError("Voice differs from the blind listening control")
    old_root = WORK / FOLDER / "train"
    verify_rows(
        "train", "target_voice", read(old_root / "manifest.json"), speech_folder=FOLDER
    )
    isolated = load(old_root / "codec.pt")
    if isolated["manifest"] != file_hash(old_root / "manifest.json"):
        raise ValueError("Changed isolated codec targets")
    grouped_scripts = [script(pair) for pair in pairs("train")]
    groups = []
    codec_hash = file_hash(BASE / "mimi.safetensors")
    if arm == "together":
        root, _ = admitted("train", parent["lexicon"])
        bank = load(run / "training-bank.pt")
        groups = bank["samples"]
        if (
            bank["provenance"]
            != {"manifest": file_hash(root / "manifest.json"), "codec": codec_hash}
            or [r["text"] for r in groups] != grouped_scripts
        ):
            raise ValueError("Wrong complete-utterance training targets")
    singles = isolated["samples"]
    by_text = {s["text"]: i for i, s in enumerate(singles)}
    ids = [
        [by_text[reply(i, value)] for i, value in enumerate(pair)]
        for pair in pairs("train")
    ]
    all_rows = groups + singles
    args = prepare_batch(all_rows, device)
    settings = {
        "arm": arm,
        "parent": file_hash(original),
        "pairs": hashlib.sha256("\n".join(grouped_scripts).encode()).hexdigest(),
        "whole_bank": file_hash(run / "training-bank.pt")
        if arm == "together"
        else None,
        "single_bank": file_hash(old_root / "codec.pt"),
        "codec": codec_hash,
        "trainer": file_hash(Path(__file__)),
        "objective": file_hash(ROOT / "code/voice.py"),
        "seed": SEED,
        "steps": STEPS,
        "training_pairs": len(grouped_scripts),
        "single_rehearsal": len(singles),
    }
    folder = run / arm
    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model = AcousticRenderer(timing_residual=True).to(device)
    model.load_state_dict(parent["weights"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.000035)
    last = folder / "last.pt"
    start, history = 0, []
    if last.exists():
        saved = load(last)
        if saved["settings"] != settings:
            raise ValueError("Resume requires identical weights, data and protocol")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start, history = saved["step"], saved["history"]
        torch.set_rng_state(saved["cpu_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(saved["gpu_rng"], device)
    total = torch.zeros((), device=device)
    for step in range(start + 1, STEPS + 1):
        rng = random.Random(SEED + step)
        pick = rng.sample(range(len(grouped_scripts)), 8)
        one = rng.sample(range(len(singles)), 8)
        if step % 4 == 0:
            one[0] = by_text[UNKNOWN]
        ix = (
            pick
            if arm == "together"
            else [len(groups) + j for k in pick for j in ids[k]]
        )
        ix = torch.tensor(ix + [len(groups) + j for j in one], device=device)
        phones, dur, raw, codes, lens, frames = (a[ix] for a in args)
        # Trim padding to the longest actual item, especially for the isolated condition.
        maxp, maxf = int(lens.max()), int(frames.max())
        loss = objectives(
            model,
            (
                phones[:, :maxp],
                dur[:, :maxp],
                raw[:, :maxf],
                codes[:, :maxf],
                lens,
                frames,
            ),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = (
            0.0000035 + 0.0000315 * (1 + math.cos(math.pi * step / STEPS)) / 2
        )
        opt.step()
        total += loss.detach()
        if step % 500 == 0:
            history.append({"step": step, "mean_loss": round(float(total) / 500, 6)})
            total.zero_()
            atomic_save(
                {
                    "settings": settings,
                    "step": step,
                    "history": history,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "gpu_rng": torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                },
                last,
            )
            write_json(folder / "progress.json", history[-1])
    out = folder / "voice.pt"
    if not out.exists():
        atomic_save(
            {**parent, "weights": model.state_dict(), "schedule_training": settings},
            out,
        )
    else:
        exported = load(out)
        if exported["schedule_training"] != settings or any(
            not v.cpu().equal(exported["weights"][k])
            for k, v in model.state_dict().items()
        ):
            raise ValueError("Existing inference weights differ")
    write_json(
        ROOT / f"results/schedule-voice-fit-{arm}.json",
        {
            "settings": settings,
            "checkpoint": file_hash(last),
            "voice_sha256": file_hash(out),
            "parameters": sum(p.numel() for p in model.parameters()),
            "history": history,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("part", choices=("prepare", "separate", "together"))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(exist_ok=True, parents=True)
    with (a.run / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.part == "prepare":
            prepare(a.run, a.device)
        else:
            fit(a.run, a.part, a.device)
