"""Train the acoustic quantizer input while preserving the parent timing and first codebook."""

import argparse
import fcntl
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .admission import verify_rows
from .clause_data import FOLDER
from .corpus import ROOT, WORK, write_json
from .refine_voice import atomic_save, decode_latent, spectral
from .voice import AcousticRenderer, prepare_batch
from .voice_text import UNKNOWN

STEPS = 12000
MILESTONES = (3000, 6000, 9000, STEPS)
SPLITS = ("train", "train-rich", "train-clauses", "train-intonation")
PROTOCOL = ROOT / "data/acoustic-code-fit.json"
PREDICTED_PREFIX_PROTOCOL = ROOT / "data/predicted-prefix-fit.json"


def targets(splits=SPLITS):
    groups, manifests = {}, {}
    for split in splits:
        root = WORK / FOLDER / split
        manifest = root / "manifest.json"
        rows = json.loads(manifest.read_text())
        verify_rows(split, "target_voice", rows, speech_folder=FOLDER)
        bank = torch.load(root / "codec.pt", map_location="cpu", weights_only=True)
        if bank["manifest"] != file_hash(manifest) or [
            r["text"] for r in bank["samples"]
        ] != [r["text"] for r in rows]:
            raise ValueError(f"Acoustic training targets disagree with {manifest}")
        groups[split] = bank["samples"]
        manifests[split] = bank["manifest"]
    return groups, manifests


def code_objective(
    projected, codes, mask, books, temperatures, *, chosen=None, reference=None
):
    # The regression targets always reconstruct the original reference codes.
    ids = codes[:, :, 1:].permute(2, 0, 1)
    stage = torch.arange(len(books), device=codes.device)[:, None, None]
    vectors = books[stage, ids]
    target = vectors.sum(0)
    prefix_vectors = vectors if chosen is None else books[stage, chosen]
    before = prefix_vectors.cumsum(0) - prefix_vectors
    x = projected.transpose(1, 2)
    prefix = before[:, mask]
    residual = x[mask][None] - prefix
    centroids = books.transpose(1, 2)
    squared_norms = books.square().sum(-1)[:, None]
    labels = ids[:, mask]
    if chosen is not None:
        # The original later ID can be wrong for the residual our own prefix leaves.
        with torch.no_grad():
            remaining = reference.transpose(1, 2)[mask][None] - prefix
            labels = (2 * torch.bmm(remaining, centroids) - squared_norms).argmax(-1)
    logits = 2 * torch.bmm(residual, centroids) - squared_norms
    ce = F.cross_entropy((logits / temperatures).flatten(0, 1), labels.flatten())
    scale = target[mask].abs().mean().detach().clamp_min(1e-4)
    error = (x - target) / scale
    return ce, error[mask].abs().mean(), error.diff(dim=1)[mask[:, 1:]].abs().mean()


def waveform_loss(codec, raw, projected, target_codes, nframes, *, through_first=False):
    q = codec.quantizer
    with torch.no_grad():
        first = q.rvq_first.encode(raw)
        rest = q.rvq_rest.vq.encode(projected, n_q=q.rvq_rest.n_q).transpose(0, 1)
        hard = codec.decode_latent(torch.cat((first, rest), dim=1))
        target = decode_latent(codec, codec.decode_latent(target_codes.transpose(1, 2)))
    continuous = q.rvq_rest.output_proj(projected)
    if through_first:
        continuous = continuous + q.rvq_first.output_proj(q.rvq_first.input_proj(raw))
    pcm = decode_latent(codec, hard + (continuous - continuous.detach()))
    valid = (
        torch.arange(pcm.size(1), device=pcm.device)[None] < nframes[:, None] * FRAME
    )
    return spectral(pcm * valid, target * valid, (256, 512, 1024, 2048))


def fit(out, bundle, device, *, predicted_prefix=False):
    voice, mimi = bundle / "voice.pt", bundle / "mimi.safetensors"
    prior = json.loads((ROOT / "results/codebook-texture-development.json").read_text())
    if (file_hash(voice), file_hash(mimi)) != (
        prior["voice_sha256"],
        prior["codec_sha256"],
    ):
        raise ValueError("Expected the reviewed candidate 05 renderer and codec")
    torch.manual_seed(6123)
    parent = torch.load(voice, map_location="cpu", weights_only=True)
    model = AcousticRenderer(
        timing_residual=parent.get("timing_residual", False), acoustic_residual=True
    )
    missing, unexpected = model.load_state_dict(parent["weights"], strict=False)
    if unexpected or set(missing) != {
        "acoustic_residual." + k for k in model.acoustic_residual.state_dict()
    }:
        raise ValueError("Unexpected parent architecture")
    model.to(device).requires_grad_(False).eval()
    adapter = model.acoustic_residual.requires_grad_(True)
    codec = MimiCodec(device, weights=mimi).model
    q = codec.quantizer
    books = torch.stack([x.embedding for x in q.rvq_rest.vq.layers[: q.rvq_rest.n_q]])
    if books.shape != (7, 2048, 256):
        raise ValueError("Expected the seven frozen acoustic centroid tables")
    temperatures = (0.15 * books.square().sum(-1).median(-1).values)[:, None, None]
    groups, manifests = targets()
    unknown = next(i for i, row in enumerate(groups["train"]) if row["text"] == UNKNOWN)
    config = {
        "parent_sha256": file_hash(voice),
        "codec_sha256": file_hash(mimi),
        "protocol_sha256": file_hash(
            PREDICTED_PREFIX_PROTOCOL if predicted_prefix else PROTOCOL
        ),
        "manifests": manifests,
        "training_utterances": {k: len(v) for k, v in groups.items()},
        "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
        "device": device,
        "steps": STEPS,
        "seed": 6123,
    }
    opt = torch.optim.AdamW(adapter.parameters(), lr=0.00025)
    last = out / "last.pt"
    done, history = 0, []
    if last.exists():
        ckpt = torch.load(last, map_location="cpu", weights_only=True)
        if ckpt["config"] != config:
            raise ValueError(
                "The run cannot be resumed with different weights or targets"
            )
        adapter.load_state_dict(ckpt["adapter"])
        opt.load_state_dict(ckpt["optimizer"])
        torch.set_rng_state(ckpt["cpu_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(ckpt["cuda_rng"], device=device)
        done, history = ckpt["step"], ckpt["history"]
    if any(
        not (out / f"voice-step-{s:06d}.pt").is_file() for s in MILESTONES if s <= done
    ):
        raise ValueError(
            "A committed training milestone is missing its inference snapshot"
        )

    def publish_step(step):
        temp = out / "fit.tmp.json"
        write_json(temp, {**config, "completed_steps": step, "history": history})
        temp.replace(out / "fit.json")

    if done:
        # Recover a summary interrupted after last.pt committed.
        publish_step(done)
    sums = torch.zeros(3, device=device)
    for step in range(done + 1, STEPS + 1):
        batch = []
        for split, pool in groups.items():
            indices = torch.randint(len(pool), (2,)).tolist()
            if split == "train" and step % 6 == 0:
                indices[0] = unknown
            batch.extend(pool[i] for i in indices)
        phones, dur, reference_latent, codes, lengths, nframes = prepare_batch(
            batch, device
        )
        with torch.no_grad():
            state, logdur, valid = model.timings(phones, lengths)
            timing = dur.float()
            if step % 3 == 0:
                timing = (
                    0.6 * timing + 0.4 * logdur.exp().round().clamp(1, 40)
                ) * valid
            z, _, mask = model.generate(state, timing, nframes)
            raw = (z * model.std + model.mean).transpose(1, 2).contiguous()
        projected = model.acoustic_projection(z, raw, mask, q)
        chosen, reference = None, None
        if predicted_prefix:
            with torch.no_grad():
                chosen = q.rvq_rest.vq.encode(projected.detach(), n_q=q.rvq_rest.n_q)
                reference = q.rvq_rest.input_proj(reference_latent.transpose(1, 2))
                if step == done + 1:
                    recovered = q.rvq_rest.vq.encode(reference, n_q=q.rvq_rest.n_q)
                    if not torch.equal(
                        recovered[:, mask], codes[:, :, 1:].permute(2, 0, 1)[:, mask]
                    ):
                        raise ValueError(
                            "Reference vectors do not reproduce the stored acoustic targets"
                        )
        ce, magnitude, delta = code_objective(
            projected,
            codes,
            mask,
            books,
            temperatures,
            chosen=chosen,
            reference=reference,
        )
        loss = 0.25 * ce + magnitude + 0.5 * delta
        if step % 8 == 0:
            loss = loss + 4 * waveform_loss(codec, raw, projected, codes, nframes)
        opt.param_groups[0]["lr"] = (
            0.000025 + 0.000225 * (1 + math.cos(math.pi * step / STEPS)) / 2
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            adapter.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        sums += torch.stack((ce, magnitude, delta)).detach()
        if step % 500 == 0:
            c, m, d = (sums / 500).tolist()
            history.append(
                {
                    "step": step,
                    "mean_code_cross_entropy": c,
                    "mean_embedding_error": m,
                    "mean_transition_error": d,
                }
            )
            sums.zero_()
            if step in MILESTONES:
                atomic_save(
                    {
                        **parent,
                        "acoustic_residual": True,
                        "weights": model.state_dict(),
                        "acoustic_residual_steps": step,
                    },
                    out / f"voice-step-{step:06d}.pt",
                )
                print(f"Completed {step} updates", flush=True)
            atomic_save(
                {
                    "config": config,
                    "step": step,
                    "adapter": adapter.state_dict(),
                    "optimizer": opt.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                    "history": history,
                },
                last,
            )
            publish_step(step)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--bundle", type=Path, default=Path("models/weights/receptionist-candidate-05")
    )
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--predicted-prefix",
        action="store_true",
        help="Retarget later acoustic codes after decoding the renderer's own earlier choices",
    )
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(a.out, a.bundle, a.device, predicted_prefix=a.predicted_prefix)
