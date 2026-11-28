"""Checkpointed contextual voice refinement on English factual replies."""

import argparse
import fcntl
import json
import math
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .acoustic_code_fit import SPLITS, code_objective, targets, waveform_loss
from .carrier_data import DESIGN, inventories
from .clause_data import FOLDER
from .corpus import ROOT, WORK, write_json
from .refine_voice import atomic_save
from .voice import CODEC, AcousticRenderer, prepare_batch
from .voice import targets as encode
from .voice_text import UNKNOWN

PARENT = Path("runs/receptionist-predicted-prefix-01/training/voice-step-009000.pt")
NEW = "train-carriers"


def fit(run, device):
    recipe = json.loads(DESIGN.read_text())
    prev = json.loads(
        (ROOT / "results/predicted-prefix-fit-development.json").read_text()
    )
    if (
        file_hash(PARENT) != recipe["parent_sha256"]
        or file_hash(CODEC) != prev["training"]["codec_sha256"]
    ):
        raise ValueError("Expected the registered voice and frozen codec")
    torch.manual_seed(recipe["seed"])
    mimi = MimiCodec(device, weights=CODEC)
    codec = mimi.model.eval().requires_grad_(False)
    q = codec.quantizer
    root = WORK / FOLDER
    if not (root / NEW / "codec.pt").exists():
        encode(NEW, mimi, FOLDER)
    data, manifest_hashes = targets((*SPLITS, NEW))
    carriers = inventories()[NEW]
    if set(carriers) != {r["text"] for r in data[NEW]}:
        raise ValueError("Unexpected carrier inventory")
    for r in data[NEW]:
        r["prefix_length"] = int(r["durations"][: carriers[r["text"]][3]].sum()) * 600
    unknown = next(r for r in data["train"] if r["text"] == UNKNOWN)
    original = torch.load(PARENT, map_location="cpu", weights_only=True)
    model = AcousticRenderer(
        timing_residual=original["timing_residual"],
        acoustic_residual=original["acoustic_residual"],
    ).to(device)
    model.load_state_dict(original["weights"])
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5)
    books = torch.stack(
        [layer.embedding for layer in q.rvq_rest.vq.layers[: q.rvq_rest.n_q]]
    )
    temps = (0.15 * books.square().sum(-1).median(-1).values)[:, None, None]
    # Mimi may cache its centroids in inference mode when preparing the targets.
    # Matmul needs a regular tensor to backpropagate into the renderer.
    first = q.rvq_first.vq.layers[0].embedding.detach().clone()
    temp = 0.15 * first.square().sum(-1).median()
    epochs = recipe["steps"]
    config = {
        "design": file_hash(DESIGN),
        "parent": file_hash(PARENT),
        "codec": file_hash(CODEC),
        "manifests": manifest_hashes,
        "bank_hashes": {s: file_hash(root / s / "codec.pt") for s in data},
        "examples": {s: len(rows) for s, rows in data.items()},
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "device": device,
        "trainer": file_hash(Path(__file__)),
        "code_objective": file_hash(ROOT / "code/acoustic_code_fit.py"),
        "renderer": file_hash(ROOT / "code/voice.py"),
    }
    out = run / "training"
    out.mkdir(exist_ok=True)
    last = out / "last.pt"
    done, history = 0, []
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError(
                "Resume requires the original weights, targets and training recipe"
            )
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        done, history = state["step"], state["history"]
    if any(
        not (out / f"voice-step-{s:06d}.pt").is_file()
        for s in recipe["checkpoints"]
        if s <= done
    ):
        raise ValueError("Committed voice snapshot missing")

    def progress(step):
        tmp = out / "fit.tmp"
        write_json(
            tmp, {"provenance": config, "completed_steps": step, "history": history}
        )
        tmp.replace(out / "fit.json")

    progress(done)
    sums = torch.zeros(4, device=device)
    for step in range(done + 1, epochs + 1):
        rng = random.Random(recipe["seed"] + step)
        rows = rng.sample(data[NEW], 4) + [rng.choice(data[s]) for s in SPLITS]
        if step % 8 == 0:
            rows[4] = unknown
        phones, duration, reference, codes, lengths, nframes = prepare_batch(
            rows, device
        )
        state, logdur, valid = model.timings(phones, lengths)
        conditioning = duration.float()
        if step % 3 == 0:
            guess = logdur.detach().exp().round().clamp(1, 40)
            conditioning = (0.8 * conditioning + 0.2 * guess) * valid
        z, sem, mask = model.generate(state, conditioning, nframes)
        raw = (z * model.std + model.mean).transpose(1, 2).contiguous()
        proj = model.acoustic_projection(z, raw, mask, q)
        with torch.no_grad():
            chosen = q.rvq_rest.vq.encode(proj.detach(), n_q=q.rvq_rest.n_q)
            refproj = q.rvq_rest.input_proj(reference.transpose(1, 2))
        ce, mag, delta = code_objective(
            proj, codes, mask, books, temps, chosen=chosen, reference=refproj
        )
        base = q.rvq_first.input_proj(raw).transpose(1, 2)[mask]
        first_ce = F.cross_entropy(
            (2 * base @ first.T - first.square().sum(-1)) / temp, codes[:, :, 0][mask]
        )
        diff = (z - (reference - model.mean) / model.std).square().mean(-1)
        boundary = torch.tensor([r["prefix_length"] for r in rows[:4]], device=device)
        centers = (torch.arange(z.size(1), device=device) + 0.5) * FRAME
        prefix = (centers[None] < boundary[:, None]) & mask[:4]
        carrier_loss = diff[:4][prefix].mean()
        timing = F.mse_loss(logdur[valid], duration[valid].float().log())
        loss = (
            diff[mask].mean()
            + 0.6 * carrier_loss
            + 0.6 * timing
            + 0.07 * F.cross_entropy(sem[mask], codes[:, :, 0][mask])
            + 0.1 * first_ce
            + 0.12 * ce
            + 0.35 * mag
            + 0.18 * delta
        )
        if step % 8 == 0:
            loss = loss + 3 * waveform_loss(
                codec, raw, proj, codes, nframes, through_first=True
            )
        opt.param_groups[0]["lr"] = (
            8e-6 + 5.2e-5 * (1 + math.cos(math.pi * step / epochs)) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sums += torch.stack([loss, carrier_loss, timing, ce]).detach()
        if step % recipe["save_every"] == 0:
            values = (sums / recipe["save_every"]).tolist()
            history.append(
                {
                    "step": step,
                    **dict(
                        zip(
                            (
                                "loss",
                                "prefix_latent_mse",
                                "log_duration_mse",
                                "acoustic_code_ce",
                            ),
                            values,
                            strict=True,
                        )
                    ),
                }
            )
            sums.zero_()
            if step in recipe["checkpoints"]:
                atomic_save(
                    {**original, "weights": model.state_dict(), "carrier_steps": step},
                    out / f"voice-step-{step:06d}.pt",
                )
            atomic_save(
                {
                    "step": step,
                    "config": config,
                    "history": history,
                    "weights": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                },
                last,
            )
            progress(step)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with (a.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(a.run, a.device)
