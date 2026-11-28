"""Refine the speech generator through the actual frozen codec and waveform spectrum."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .admission import SPEECH_FOLDERS
from .corpus import ROOT, WORK, write_json
from .pitch_training import terminal_periodicity, training_pairs
from .voice import CODEC, AcousticRenderer, prepare_batch
from .voice_text import UNKNOWN


def decode_latent(codec, z):
    emb = codec._to_encoder_framerate(z)
    if codec.decoder_transformer is not None:
        (emb,) = codec.decoder_transformer(emb)
    return codec.decoder(emb).squeeze(1)


def spectral(x, y, resolutions=(256, 512, 1024)):
    losses = []
    for n in resolutions:
        window = torch.hann_window(n, device=x.device)

        def stft(wav, n=n, window=window):
            return torch.stft(
                wav, n, hop_length=n // 4, window=window, return_complex=True
            ).abs()

        a, b = stft(x), stft(y)
        losses.append(
            (torch.log1p(25 * a) - torch.log1p(25 * b)).abs().mean()
            + (a - b).abs().mean() / b.mean().clamp_min(0.02)
        )
    return torch.stack(losses).mean()


def atomic_save(payload, path):
    temp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temp)
    temp.replace(path)


def refine(
    parent,
    out,
    steps,
    device,
    *,
    distill=False,
    resume=False,
    through=None,
    save_every=500,
    speech_folder="speech",
    clauses=False,
    intonation_controls=None,
):
    pitch = intonation_controls is not None
    if pitch and not clauses:
        raise ValueError(
            "Intonation uses the frozen timing and acoustic-only clause fit"
        )
    through = steps if through is None else through
    if not 0 < through <= steps or save_every < 1:
        raise ValueError("Invalid session or snapshot interval")
    if clauses and (not distill or speech_folder != "speech-meridiem-v2"):
        raise ValueError(
            "Clause refinement requires distillation and the corrected voice corpus"
        )
    torch.manual_seed(431)
    torch.set_float32_matmul_precision("high")
    codec = MimiCodec(device, weights=CODEC).model
    q = codec.quantizer
    root = WORK / speech_folder
    saved = torch.load(parent, map_location="cpu", weights_only=True)
    if speech_folder != "speech":
        saved["lexicon"] = json.loads((root / "lexicon.json").read_text())
    model = AcousticRenderer(timing_residual=saved.get("timing_residual", False)).to(
        device
    )
    model.load_state_dict(saved["weights"])
    if clauses:
        # Keep the exact phone states and duration predictions reviewed in candidate 02.
        model.requires_grad_(False).eval()
        for module in (
            model.phase,
            model.frame,
            model.acoustic,
            model.out,
            model.semantic,
        ):
            module.requires_grad_(True).train()

    def load_samples(split):
        encoded = torch.load(root / split / "codec.pt", weights_only=True)
        if encoded["manifest"] != file_hash(root / split / "manifest.json"):
            raise ValueError(f"Stale frozen features for {split}")
        return encoded["samples"]

    rows = load_samples("train")
    extra = load_samples("train-rich") if distill and not pitch else []
    long_rows = load_samples("train-clauses") if clauses else []
    if pitch:
        pitch_rows = load_samples("train-intonation")
        pairs, qualified = training_pairs(
            pitch_rows, intonation_controls, root / "train-intonation/codec.pt"
        )

    parent_hash = file_hash(parent)
    unknown = next(i for i, r in enumerate(rows) if r["text"] == UNKNOWN)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=0.00004 if distill else 0.00007)
    settings = {
        "parent_sha256": parent_hash,
        "codec_sha256": file_hash(CODEC),
        "distill": distill,
        "seed": 431,
        "steps": steps,
        "device": str(device),
        "training_manifests": {
            s: file_hash(root / s / "manifest.json")
            for s in (("train", "train-rich") if distill and not pitch else ("train",))
        },
    }
    if clauses:
        settings.update(
            clauses=True,
            trainable_parameters=sum(p.numel() for p in trainable),
            batch_counts={"train": 2, "train-rich": 1, "train-clauses": 3},
        )
        settings["training_manifests"]["train-clauses"] = file_hash(
            root / "train-clauses/manifest.json"
        )
    if pitch:
        settings["training_manifests"]["train-intonation"] = file_hash(
            root / "train-intonation/manifest.json"
        )
        settings.update(
            batch_counts={"train": 1, "train-clauses": 1, "train-intonation": 4},
            pitch_controls_sha256=file_hash(intonation_controls),
            protocol_sha256=file_hash(ROOT / "data/intonation-fit.json"),
        )
    out.mkdir(parents=True, exist_ok=resume)
    recipe = out / "recipe.json"
    if resume and recipe.exists() and json.loads(recipe.read_text()) != settings:
        raise ValueError("Different training recipe")
    if resume and not recipe.exists() and any(out.iterdir()):
        raise ValueError("Existing training directory lacks a recipe")
    if not recipe.exists():
        tmp_recipe = out / "recipe.tmp"
        write_json(tmp_recipe, settings)
        tmp_recipe.replace(recipe)
    last = out / "last.pt"
    completed = 0
    history = []
    if resume and last.exists():
        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        if checkpoint["settings"] != settings:
            raise ValueError("Resume configuration disagrees with saved training state")
        completed = checkpoint["step"]
        if completed > through:
            raise ValueError("Requested session endpoint predates checkpoint")
        model.load_state_dict(checkpoint["weights"])
        opt.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["cpu_rng"])
        if str(device).startswith("cuda"):
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device=device)
        history = checkpoint["history"]
    if completed == through:
        return model
    summed = torch.zeros(4 if pitch else 3, device=device)
    window_start = completed
    for step in range(completed + 1, through + 1):
        count = settings["batch_counts"]["train"] if clauses else 4
        ids = torch.randint(len(rows), (count,)).tolist()
        if step % (6 if distill else 20) == 0:
            ids[0] = unknown
        batch = [rows[i] for i in ids]
        if distill and not pitch:
            batch.extend(
                extra[i]
                for i in torch.randint(len(extra), (1 if clauses else 2,)).tolist()
            )
        if clauses:
            batch.extend(
                long_rows[i]
                for i in torch.randint(
                    len(long_rows), (settings["batch_counts"]["train-clauses"],)
                ).tolist()
            )
        if pitch:
            for pool in (qualified, pairs):
                batch.extend(pool[int(torch.randint(len(pool), ()))])
        phones, dur, z, codes, lengths, nframes = prepare_batch(batch, device)
        state, logdur, pvalid = model.timings(phones, lengths)
        # Occasionally use predicted timing so the acoustic generator encounters its own alignments.
        cond = dur.float()
        if step % 3 == 0:
            guess = logdur.detach().exp().round().clamp(1, 40)
            cond = torch.where(pvalid, 0.6 * cond + 0.4 * guess, 0)
        out_z, semantic, mask = model.generate(state, cond, nframes)
        raw = ((out_z * model.std + model.mean).transpose(1, 2)).contiguous()
        with torch.no_grad():
            target_latent = codec.decode_latent(codes.transpose(1, 2))
            target = decode_latent(codec, target_latent)
            selected = q.encode(raw)
            quantized = codec.decode_latent(selected)
        # Straight-through derivative follows the two frozen vector-quantizer projections.
        projected = sum(
            part.output_proj(part.input_proj(raw)) for part in (q.rvq_first, q.rvq_rest)
        )
        decoder_input = quantized + (projected - projected.detach())
        signal = decode_latent(codec, decoder_input)
        # Match only valid samples. Padding would otherwise train an artificial tail.
        valid = (
            torch.arange(signal.size(1), device=device)[None] < nframes[:, None] * FRAME
        )
        resolutions = (256, 512, 1024, 2048) if distill else (256, 512, 1024)
        acoustic = spectral(signal * valid, target * valid, resolutions)
        latent = (out_z[mask] - (z[mask] - model.mean) / model.std).square().mean()
        timing = F.mse_loss(logdur[pvalid], dur[pvalid].float().log())
        semantic_loss = F.cross_entropy(semantic[mask], codes[:, :, 0][mask])
        loss = acoustic + 0.6 * latent + 0.07 * semantic_loss
        if not clauses:
            loss = loss + 0.8 * timing
        if distill:
            # Use the actual eight-code inputs to Mimi's decoder. Adjacent-frame
            # differences supervise transitions that single-frame regression smooths.
            actual = decoder_input.transpose(1, 2)
            teacher = target_latent.transpose(1, 2)
            scale = teacher[mask].abs().mean().clamp_min(0.001)
            level = (actual[mask] - teacher[mask]).abs().mean() / scale
            transition = (
                torch.diff(actual - teacher, dim=1)[mask[:, 1:]].abs().mean() / scale
            )
            loss = loss + 0.35 * level + 0.25 * transition
        if pitch:
            periodicity = terminal_periodicity(signal[-4:], target[-4:], nframes[-4:])
            loss = loss + 2 * periodicity
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if clauses:
            opt.param_groups[0]["lr"] = 4e-6 + 8e-6 * (
                1 + math.cos(math.pi * step / steps)
            )
        elif distill and steps >= 20000:
            progress = min(1.0, max(0.0, (step - 2000) / 18000))
            opt.param_groups[0]["lr"] = 1.0e-5 + 1.5e-5 * (
                1 + math.cos(math.pi * progress)
            )
        opt.step()
        metrics = [loss.detach(), acoustic.detach(), latent.detach()]
        if pitch:
            metrics.append(periodicity.detach())
        summed += torch.stack(metrics)
        if step % save_every == 0 or step == through:
            average = (summed / (step - window_start)).tolist()
            row = {
                "step": step,
                "window_steps": step - window_start,
                "learning_rate": opt.param_groups[0]["lr"],
                "mean_training_loss": average[0],
                "mean_spectrum": average[1],
                "mean_latent": average[2],
            }
            history.append(row)
            if pitch:
                row["mean_terminal_periodicity_error"] = average[3]
            inference = {
                **saved,
                "weights": model.state_dict(),
                "refinement_steps": step,
            }
            # Publish inference first. Only last.pt commits the resumable step.
            atomic_save(inference, out / "voice.pt")
            if step == through:
                atomic_save(inference, out / f"voice-step-{step:06}.pt")
            atomic_save(
                {
                    "settings": settings,
                    "step": step,
                    "weights": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "cpu_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device)
                    if str(device).startswith("cuda")
                    else None,
                    "history": history,
                },
                last,
            )
            temp_report = out / "fit.tmp.json"
            write_json(
                temp_report,
                {
                    **settings,
                    "completed_steps": step,
                    "training_scripts": len(rows)
                    + len(long_rows)
                    + (len(pitch_rows) if pitch else len(extra)),
                    "examples_per_update": 6 if distill else 4,
                    "spectral_resolutions": list(resolutions),
                    "history": history,
                },
            )
            temp_report.replace(out / "fit.json")
            summed.zero_()
            window_start = step
            if step == through:
                print(f"Completed {step} updates", flush=True)
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=650)
    p.add_argument(
        "--distill",
        action="store_true",
        help="Fit decoded spectra and quantized decoder-input transitions on both single-voice training inventories.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Restore model, optimizer, step and random number generators from last.pt.",
    )
    p.add_argument(
        "--through", type=int, help="Stop this session at this absolute update."
    )
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--speech-folder", choices=SPEECH_FOLDERS, default="speech")
    p.add_argument(
        "--intonation-controls",
        type=Path,
        help="Use admitted, matched training pitch pairs with the acoustic-only fit",
    )
    p.add_argument(
        "--clauses",
        action="store_true",
        help="Refine acoustic weights on long clauses with the reviewed phoneme states and durations fixed.",
    )
    a = p.parse_args()
    refine(
        a.parent,
        a.out,
        a.steps,
        a.device,
        distill=a.distill,
        resume=a.resume,
        through=a.through,
        save_every=a.save_every,
        speech_folder=a.speech_folder,
        clauses=a.clauses,
        intonation_controls=a.intonation_controls,
    )
