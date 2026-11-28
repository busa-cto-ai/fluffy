"""Cross full-minute training coverage with conversational rehearsal on one frozen-codec voice."""

import argparse
import fcntl
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .admission import verify_rows
from .clause_data import FOLDER
from .confirmation_data import DEV
from .confirmation_data import TRAIN as CONVERSATION
from .confirmation_data import scripts as confirmation_scripts
from .corpus import ROOT, WORK, write_json
from .listener_review import read
from .minute_curriculum_data import TRAIN, design
from .reasoning_data import BASE
from .refine_voice import atomic_save
from .teacher import phone_ids
from .voice import AcousticRenderer, objectives, prepare_batch, read_pcm
from .voice_text import UNKNOWN, reply
from .weekday_states import load

PARENT = Path("runs/receptionist-schedule-voice-01/separate/voice.pt")
ARMS = ("grid", "minutes", "language", "combined")
LANGUAGE = ("train-rich", "train-intonation", CONVERSATION)
STEPS = 8000
SEED = 9461


def admitted(split):
    root = WORK / FOLDER / split
    rows = read(root / "manifest.json")
    verify_rows(split, "target_voice", rows, speech_folder=FOLDER)
    return root, rows


@torch.inference_mode()
def encode(run, splits, device):
    codec = MimiCodec(device, weights=BASE / "mimi.safetensors")
    lex = load(PARENT)["lexicon"]
    for s in splits:
        folder, rows = admitted(s)
        expected = (
            confirmation_scripts()[s]
            if s == CONVERSATION
            else [reply(i, v) for i, v in design()[s]]
        )
        if [r["text"] for r in rows] != expected:
            raise ValueError("Wrong training inventory")
        name = run / (s + ".pt")
        manifest = file_hash(folder / "manifest.json")
        codec_hash = file_hash(BASE / "mimi.safetensors")
        if name.exists():
            existing = load(name)
            if (existing["manifest"], existing["codec"]) != (manifest, codec_hash):
                raise ValueError("Codec bank inputs changed")
            continue
        samples = []
        for i in range(0, len(rows), 8):
            batch = rows[i : i + 8]
            waves = []
            for row in batch:
                pcm = read_pcm(folder / row["wav"])
                durations = row["durations"]
                length = sum(durations) * 600
                if (
                    row["phones"] != phone_ids(row["text"], lex)
                    or len(durations) != len(row["phones"])
                    or min(durations) <= 0
                    or len(pcm) != length + 12000
                    or pcm[-12000:].any()
                ):
                    raise ValueError("Incomplete or misaligned voice target")
                frames = math.ceil(length / FRAME) + 2
                waves.append(
                    torch.from_numpy(pcm[: frames * FRAME].astype(np.float32) / 32768)
                )
            wave = pad_sequence(waves, batch_first=True).to(device)
            raw = codec.model.encode_to_latent(wave[:, None], quantize=False)
            codes = codec.model.quantizer.encode(raw)
            for j, (row, w) in enumerate(zip(batch, waves, strict=True)):
                n = w.numel() // FRAME
                samples.append(
                    {
                        "text": row["text"],
                        "phones": torch.tensor(row["phones"]),
                        "durations": torch.tensor(row["durations"]),
                        "latent": raw[j, :, :n].T.cpu().float().clone(),
                        "codes": codes[j, :, :n].T.cpu().clone(),
                    }
                )
        atomic_save(
            {"samples": samples, "manifest": manifest, "codec": codec_hash}, name
        )


def fit(run, arm, device):
    parent = load(PARENT)
    if (
        file_hash(PARENT)
        != read(ROOT / "results/schedule-voice-fit-separate.json")["voice_sha256"]
    ):
        raise ValueError("Unexpected starting voice")
    minute = arm in ("minutes", "combined")
    language = arm in ("language", "combined")
    rows = []
    pools = {}
    banks = {}
    held = {
        r["text"].lower().rstrip("?.!")
        for r in read(WORK / FOLDER / DEV / "manifest.json")
    }
    for split in ("train", *(TRAIN if minute else ()), *(LANGUAGE if language else ())):
        folder, manifest = admitted(split)
        path = (
            run / (split + ".pt")
            if split in (*TRAIN, CONVERSATION)
            else folder / "codec.pt"
        )
        bank = load(path)
        if bank["manifest"] != file_hash(folder / "manifest.json") or [
            s["text"] for s in bank["samples"]
        ] != [r["text"] for r in manifest]:
            raise ValueError("Different training bank")
        samples = bank["samples"]
        if split in LANGUAGE:
            samples = [
                v for v in samples if v["text"].lower().rstrip("?.!") not in held
            ]
        pools[split] = list(range(len(rows), len(rows) + len(samples)))
        banks[split] = {
            "sha256": file_hash(path),
            "manifest": bank["manifest"],
            "used": len(samples),
        }
        rows.extend(samples)
    unknown = next(k for k in pools["train"] if rows[k]["text"] == UNKNOWN)
    clocks = (
        [k for s in TRAIN for k in pools[s]]
        if minute
        else [
            k
            for k in pools["train"]
            if rows[k]["text"].startswith(("We open at", "We close at"))
        ]
    )
    speech = pools["train"]
    args = prepare_batch(rows, device)
    folder = run / arm
    folder.mkdir(exist_ok=True)
    prov = {
        "arm": arm,
        "seed": SEED,
        "steps": STEPS,
        "parent": file_hash(PARENT),
        "banks": banks,
        "mimi": file_hash(BASE / "mimi.safetensors"),
        "trainer": file_hash(Path(__file__)),
        "objective": file_hash(ROOT / "code/voice.py"),
        "batch_size": 24,
    }
    torch.manual_seed(SEED)
    model = AcousticRenderer(timing_residual=True).to(device)
    model.load_state_dict(parent["weights"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-5)
    checkpoint = folder / "last.pt"
    start, history = 0, []
    if checkpoint.exists():
        ck = load(checkpoint)
        if ck["provenance"] != prov:
            raise ValueError("Resume requires the same conditions")
        model.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        start, history = ck["step"], ck["history"]
        torch.set_rng_state(ck["rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(ck["gpu_rng"], device)
    total = torch.zeros((), device=device)
    for step in range(start + 1, STEPS + 1):
        clock_rng, base_rng, lang_rng = (
            random.Random(3 * (SEED + step) + i) for i in range(3)
        )
        base = base_rng.sample(speech, 8)
        if step % 4 == 0:
            base[0] = unknown
        if language:
            extra = [
                k
                for s, n in zip(LANGUAGE, (4, 2, 2), strict=True)
                for k in lang_rng.sample(pools[s], n)
            ]
        else:
            extra = lang_rng.sample(speech, 8)
        ix = torch.tensor(clock_rng.sample(clocks, 8) + base + extra, device=device)
        phones, dur, raw, codes, lens, frames = (v[ix] for v in args)
        npmax, nf = int(lens.max()), int(frames.max())
        loss = objectives(
            model,
            (
                phones[:, :npmax],
                dur[:, :npmax],
                raw[:, :nf],
                codes[:, :nf],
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
            history.append({"step": step, "mean_loss": float(total) / 500})
            total.zero_()
            atomic_save(
                {
                    "step": step,
                    "weights": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "provenance": prov,
                    "history": history,
                    "rng": torch.get_rng_state(),
                    "gpu_rng": torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                },
                checkpoint,
            )
            write_json(folder / "progress.json", history[-1])
    out = folder / "voice.pt"
    if not out.exists():
        atomic_save(
            {**parent, "weights": model.state_dict(), "minute_curriculum": prov}, out
        )
    else:
        prev = load(out)
        if prev["minute_curriculum"] != prov or any(
            not t.cpu().equal(prev["weights"][k]) for k, t in model.state_dict().items()
        ):
            raise ValueError("Existing export differs")
    write_json(
        ROOT / f"results/minute-curriculum-fit-{arm}.json",
        {
            "provenance": prov,
            "checkpoint": file_hash(checkpoint),
            "voice": file_hash(out),
            "history": history,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("part", choices=("encode-minutes", "encode-language", *ARMS))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / (a.part + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.part.startswith("encode-"):
            encode(
                a.run,
                TRAIN if a.part == "encode-minutes" else (CONVERSATION,),
                a.device,
            )
        else:
            fit(a.run, a.part, a.device)
