"""Fit the receptionist voice on paired terminal pitch and exact factual literals."""

import argparse
import fcntl
import math
import random
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .acoustic_code_fit import SPLITS, code_objective, targets, waveform_loss
from .carrier_data import PAIRED, inventories
from .clause_data import FOLDER
from .corpus import FIELDS, ROOT, WORK, inventory, write_json
from .listener_review import read
from .pitch_training import training_pairs
from .refine_voice import atomic_save, decode_latent, spectral
from .teacher import phone_ids
from .voice import CODEC, AcousticRenderer, prepare_batch
from .voice_text import UNKNOWN, reply

CONTROLS = Path("runs/receptionist-intonation-data-01")


def lag_features(pcm):
    """Pitch from local autocorrelation peaks, with a soft pitch gradient."""
    windows = pcm.unfold(-1, 960, 240)
    taper = torch.hann_window(960, periodic=False, device=pcm.device)
    signal = (windows - windows.mean(-1, keepdim=True)) * taper
    power = torch.fft.rfft(signal, n=2048).abs().square()
    corr = torch.fft.irfft(power, n=2048)
    corr = corr / corr[..., :1].clamp_min(1e-6)
    lo, hi = 24000 // 420, 24000 // 70
    lags = corr[..., lo:hi]
    peaks = (lags > corr[..., lo - 1 : hi - 1]) & (lags >= corr[..., lo + 1 : hi + 1])
    maximum = lags.masked_fill(~peaks, -1).amax(-1, keepdim=True)
    accepted = peaks & (lags >= 0.88 * maximum)
    index = accepted.int().argmax(-1)
    pitch = 12 * torch.log2(24000 / torch.arange(lo, hi, device=pcm.device))
    soft = ((24 * lags).softmax(-1) * pitch).sum(-1)
    estimate = pitch[index] + (soft - soft.detach())
    voiced = (maximum.squeeze(-1) > 0.36) & (windows.square().mean(-1) > 1e-5)
    return estimate, voiced


def pitch_movement(pitch, voiced):
    remaining = voiced.flip((1,)).long().cumsum(1).flip((1,))

    # Both medians use 16 voiced frames. Padding and unvoiced gaps do not enter.
    def middle(mask):
        ordered = pitch.masked_fill(~mask, 1e3).sort(dim=1).values
        return ordered[:, 7:9].mean(1)

    late = middle(voiced & (remaining <= 16))
    early = middle(voiced & (remaining > 16) & (remaining <= 32))
    return late - early


def pair_loss(pcm, target, nframes, contrast):
    with torch.no_grad():
        ref, voiced = lag_features(target)
        ends = 960 + 240 * torch.arange(ref.size(1), device=ref.device)
        voiced = voiced & (ends <= nframes[:, None] * FRAME)
        usable = (voiced.sum(1) >= 32).all()
        reference = pitch_movement(ref, voiced)
    pred, _ = lag_features(pcm)
    predicted = pitch_movement(pred, voiced)
    absolute = F.smooth_l1_loss(predicted, reference)
    relative = F.smooth_l1_loss(
        predicted[1] - predicted[0], predicted.new_tensor(contrast)
    )
    return (0.5 * absolute + relative) * usable


def decoded_pair_loss(codec, raw, projected, codes, nframes, contrast):
    q = codec.quantizer
    with torch.no_grad():
        first = q.rvq_first.encode(raw)
        rest = q.rvq_rest.vq.encode(projected, n_q=q.rvq_rest.n_q).transpose(0, 1)
        hard = codec.decode_latent(torch.cat((first, rest), dim=1))
        reference = decode_latent(codec, codec.decode_latent(codes.transpose(1, 2)))
    soft = q.rvq_rest.output_proj(projected) + q.rvq_first.output_proj(
        q.rvq_first.input_proj(raw)
    )
    pcm = decode_latent(codec, hard + (soft - soft.detach()))
    valid = (
        torch.arange(pcm.size(1), device=pcm.device)[None] < nframes[:, None] * FRAME
    )
    texture = spectral(pcm * valid, reference * valid, (256, 512, 1024, 2048))
    return texture, pair_loss(pcm, reference, nframes, contrast)


def fit(run, device, *, phrase_coverage=False):
    cfg = read(PAIRED)
    original_path = Path(cfg["parent"])
    prior = read(ROOT / "results/carrier-voice-development.json")
    if not file_hash(original_path) == cfg["parent_sha256"] == prior["selected_sha256"]:
        raise ValueError("Starting voice differs from the evaluated carrier checkpoint")
    group, manifests = targets((*SPLITS, "train-carriers"))
    config = prior["training"]["provenance"]
    banks = {s: file_hash(WORK / FOLDER / s / "codec.pt") for s in group}
    if (file_hash(CODEC), manifests, banks) != (
        config["codec"],
        config["manifests"],
        config["bank_hashes"],
    ):
        raise ValueError("Training audio or Mimi differs from the carrier study")
    parent = torch.load(original_path, map_location="cpu", weights_only=True)
    torch.manual_seed(cfg["seed"])
    model = AcousticRenderer(
        timing_residual=parent["timing_residual"],
        acoustic_residual=parent["acoustic_residual"],
    ).to(device)
    model.load_state_dict(parent["weights"])
    codec = MimiCodec(device, weights=CODEC).model.eval().requires_grad_(False)
    q = codec.quantizer
    books = torch.stack(
        [layer.embedding for layer in q.rvq_rest.vq.layers[: q.rvq_rest.n_q]]
    )
    temp = (0.15 * books.square().sum(-1).median(-1).values)[:, None, None]
    first = q.rvq_first.vq.layers[0].embedding.detach().clone()
    norms = first.square().sum(-1)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-5)
    # Factual frames are measured from phone alignment before the value through the last phone.
    carriers = inventories()["train-carriers"]
    rooms, times = [], []
    for r in group["train"] + group["train-carriers"]:
        text = r["text"]
        if text == UNKNOWN:
            unknown = r
            continue
        if text in carriers:
            boundary = carriers[text][3]
        else:
            prefix = next(
                p
                for p in ("Please use room", "We open at", "We close at")
                if text.startswith(p)
            )
            boundary = len(phone_ids(prefix, parent["lexicon"])) - 1
            if prefix == "Please use room":
                rooms.append(r)
            else:
                times.append(r)
        r["value_start"] = int(r["durations"][:boundary].sum()) * 600
        r["value_end"] = int(r["durations"].sum()) * 600

    time_texts = {
        reply(i, v)
        for i, name in enumerate(FIELDS[:2])
        for v in inventory("train", name)
        if int(v[-2:])
    }
    times = [r for r in times if r["text"] in time_texts]
    path = CONTROLS / "train-intonation-contrasts.json"
    pairs, qualified = training_pairs(
        group["train-intonation"], path, WORK / FOLDER / "train-intonation/codec.pt"
    )
    contrasts = {r["words"]: r["contrast"]["codec"] for r in read(path)}
    by_sign = [
        [pair for pair in qualified if (contrasts[pair[0]["text"][:-1]] > 0) == sign]
        for sign in (False, True)
    ]
    settings = {
        "protocol": file_hash(PAIRED),
        "parent": file_hash(original_path),
        "codec": file_hash(CODEC),
        "banks": banks,
        "manifests": manifests,
        "contrast_trace": file_hash(path),
        "qualified_by_sign": list(map(len, by_sign)),
        "train_rooms": len(rooms),
        "train_nonzero_minute_times": len(times),
        "trainer": file_hash(Path(__file__)),
        "objectives": file_hash(ROOT / "code/acoustic_code_fit.py"),
        "renderer": file_hash(ROOT / "code/voice.py"),
        "device": device,
    }
    matches = None
    if phrase_coverage:
        from .phrase_exposure import FIT, pool, replace

        if read(FIT)["step"] != cfg["steps"]:
            raise ValueError("Exposure comparison requires matched endpoint steps")
        matches, settings["phrase_coverage"] = pool(carriers, parent["lexicon"])
    out = run / "training"
    out.mkdir(exist_ok=True)
    last = out / "last.pt"
    done, history = 0, []
    sampled = Counter()
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError(
                "Resume requires the same assets, training code, and settings"
            )
        done, history = state["step"], state["history"]
        if phrase_coverage:
            sampled.update(state["coverage_samples"])
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda_rng"], device)
    if any(
        not (out / f"voice-step-{s:06d}.pt").exists()
        for s in cfg["checkpoints"]
        if s <= done
    ):
        raise ValueError("An inference snapshot is missing")

    def progress(step):
        path = out / "fit.tmp"
        receipt = {"settings": settings, "completed_steps": step, "history": history}
        if phrase_coverage:
            receipt.update(
                substitutions=sampled.total(), distinct_new_lines=len(sampled)
            )
        write_json(path, receipt)
        path.replace(out / "fit.json")

    progress(done)
    sums = torch.zeros(3, device=device)
    for step in range(done + 1, cfg["steps"] + 1):
        rng = random.Random(cfg["seed"] + step)
        # Every fourth update decodes a pair. Alternate the sign on those updates.
        pair = rng.choice(by_sign[(step // 4) % 2] if step % 4 == 0 else pairs)
        rows = [
            *pair,
            rng.choice(rooms),
            rng.choice(times),
            *rng.sample(group["train-carriers"], 2),
            rng.choice(group["train-rich" if step % 2 else "train-clauses"]),
            unknown if step % 8 == 0 else rng.choice(group["train"]),
        ]
        if matches is not None:
            replacement = replace(rows, matches, step, cfg["seed"])
            if replacement is not None:
                sampled[replacement] += 1
        phones, dur, target, codes, lengths, nframes = prepare_batch(rows, device)
        state, logdur, valid = model.timings(phones, lengths)
        conditioning = dur.float()
        if step % 3 == 0 and step % 4:
            conditioning = (
                0.8 * conditioning + 0.2 * logdur.detach().exp().round().clamp(1, 40)
            ) * valid
        z, sem, mask = model.generate(state, conditioning, nframes)
        raw = (z * model.std + model.mean).transpose(1, 2).contiguous()
        proj = model.acoustic_projection(z, raw, mask, q)
        with torch.no_grad():
            chosen = q.rvq_rest.vq.encode(proj.detach(), n_q=q.rvq_rest.n_q)
            ref = q.rvq_rest.input_proj(target.transpose(1, 2))
        ce, mag, delta = code_objective(
            proj, codes, mask, books, temp, chosen=chosen, reference=ref
        )
        base = q.rvq_first.input_proj(raw).transpose(1, 2)[mask]
        first_ce = F.cross_entropy(
            (2 * base @ first.T - norms) / (0.15 * norms.median()), codes[:, :, 0][mask]
        )
        err = (z - (target - model.mean) / model.std).square().mean(-1)
        centers = (torch.arange(z.size(1), device=device) + 0.5) * FRAME
        a, b = [
            torch.tensor([r[k] for r in rows[2:6]], device=device)[:, None]
            for k in ("value_start", "value_end")
        ]
        literal = err[2:6][(centers >= a) & (centers < b) & mask[2:6]].mean()
        loss = (
            err[mask].mean()
            + 0.7 * literal
            + 0.6 * F.mse_loss(logdur[valid], dur[valid].float().log())
            + 0.07 * F.cross_entropy(sem[mask], codes[:, :, 0][mask])
            + 0.1 * first_ce
            + 0.12 * ce
            + 0.35 * mag
            + 0.18 * delta
        )
        pitch = z.new_zeros(())
        if step % 4 == 0:
            wave, pitch = decoded_pair_loss(
                codec,
                raw[:2],
                proj[:2],
                codes[:2],
                nframes[:2],
                contrasts[pair[0]["text"][:-1]],
            )
            loss = loss + 2 * wave + 0.12 * pitch
        if step % 8 == 0:
            loss = loss + 3 * waveform_loss(
                codec, raw[2:6], proj[2:6], codes[2:6], nframes[2:6], through_first=True
            )
        opt.param_groups[0]["lr"] = 5e-6 + 1.5e-5 * (
            1 + math.cos(math.pi * step / cfg["steps"])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sums += torch.stack((loss, literal, 4 * pitch)).detach()
        if step % cfg["save_every"] == 0:
            avg = (sums / cfg["save_every"]).tolist()
            history.append(
                dict(
                    zip(
                        ("step", "loss", "literal_mse", "pitch_loss"),
                        (step, *avg),
                        strict=True,
                    )
                )
            )
            sums.zero_()
            if step in cfg["checkpoints"]:
                atomic_save(
                    {**parent, "weights": model.state_dict(), "paired_steps": step},
                    out / f"voice-step-{step:06d}.pt",
                )
            atomic_save(
                {
                    "step": step,
                    "weights": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device)
                    if device.startswith("cuda")
                    else None,
                    "settings": settings,
                    "history": history,
                    **({"coverage_samples": dict(sampled)} if phrase_coverage else {}),
                },
                last,
            )
            progress(step)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--phrase-coverage", action="store_true")
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args.run, args.device, phrase_coverage=args.phrase_coverage)
