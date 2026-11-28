"""Train two matched seven-stage acoustic heads with identical frozen speech features."""

import argparse
import copy
import fcntl
import math
import random
from pathlib import Path

import torch

from src.admission import file_hash
from src.codec import FRAME, MimiCodec

from .acoustic_code_fit import SPLITS, targets
from .carrier_data import DEPTH
from .clause_data import FOLDER
from .codec_depth import CodeTables, DepthHead
from .corpus import FIELDS, ROOT, WORK, inventory, write_json
from .listener_review import read
from .paired_voice import CONTROLS, pair_loss
from .pitch_training import training_pairs
from .refine_voice import atomic_save, decode_latent, spectral
from .voice import CODEC, AcousticRenderer, prepare_batch
from .voice_text import UNKNOWN, reply

ARMS = ("blind", "conditioned")


def sample_pools(groups):
    contrast_path = CONTROLS / "train-intonation-contrasts.json"
    pairs, qualified = training_pairs(
        groups["train-intonation"],
        contrast_path,
        WORK / FOLDER / "train-intonation/codec.pt",
    )
    contrast = {r["words"]: r["contrast"]["codec"] for r in read(contrast_path)}
    by_sign = [
        [p for p in qualified if (contrast[p[0]["text"][:-1]] > 0) == sign]
        for sign in (False, True)
    ]
    numbers = {
        reply(i, v)
        for i, name in enumerate(FIELDS[:2])
        for v in inventory("train", name)
        if int(v[-2:])
    }
    times = [r for r in groups["train"] if r["text"] in numbers]
    rooms = [r for r in groups["train"] if r["text"].startswith("Please use room ")]
    unknown = next(r for r in groups["train"] if r["text"] == UNKNOWN)
    return pairs, by_sign, contrast, times, rooms, unknown


def objective(
    head,
    inputs,
    tables,
    codec,
    *,
    contrast=None,
    classification=1.0,
    spectral_weight=1.5,
):
    frame, projected, first, target, codes, mask, nframes, reference_sum = inputs
    chosen, ce, embedding = head(
        frame, projected, first, tables, reference=target, valid=mask
    )
    scale = reference_sum[mask].abs().mean().clamp_min(1e-4)
    difference = (embedding - reference_sum) / scale
    loss = (
        classification * ce
        + 0.8 * difference[mask].abs().mean()
        + 0.3 * difference.diff(dim=1)[mask[:, 1:]].abs().mean()
    )
    if contrast is not None:
        # Forward uses the same seven hard IDs as deployment. The soft paths carry gradients only.
        n = 4
        q = codec.quantizer.rvq_rest
        with torch.no_grad():
            hard = codec.decode_latent(torch.cat((first[:n, None], chosen[:n]), dim=1))
            truth = decode_latent(codec, codec.decode_latent(codes[:n].transpose(1, 2)))
        soft = q.output_proj(embedding[:n].transpose(1, 2))
        audio = decode_latent(codec, hard + (soft - soft.detach()))
        valid = (
            torch.arange(audio.size(1), device=audio.device)[None]
            < nframes[:n, None] * FRAME
        )
        loss = (
            loss
            + spectral_weight
            * spectral(audio * valid, truth * valid, (256, 512, 1024, 2048))
            + 0.08 * pair_loss(audio[:2], truth[:2], nframes[:2], contrast)
        )
    return loss, ce


def fit(run, device, *, loss_balance=False):
    design = ROOT / "data/voice-loss-balance.json" if loss_balance else DEPTH
    cfg = read(design)
    recipes = cfg.get(
        "arms",
        {name: {"mode": name, "classification": 1.0, "spectral": 1.5} for name in ARMS},
    )
    p = Path(cfg["parent"])
    old = read(ROOT / "results/paired-carrier-development.json")
    if not file_hash(p) == cfg["parent_sha256"] == old["selected_sha256"]:
        raise ValueError("The registered parent differs from the calibrated voice")
    groups, manifests = targets((*SPLITS, "train-carriers"))
    prior = old["training"]["settings"]
    banks = {s: file_hash(WORK / FOLDER / s / "codec.pt") for s in groups}
    if (file_hash(CODEC), banks, manifests) != (
        prior["codec"],
        prior["banks"],
        prior["manifests"],
    ):
        raise ValueError("Training inventory or frozen Mimi changed")
    original = torch.load(p, map_location="cpu", weights_only=True)
    base = (
        AcousticRenderer(
            timing_residual=original["timing_residual"],
            acoustic_residual=original["acoustic_residual"],
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    base.load_state_dict(original["weights"])
    codec = MimiCodec(device, weights=CODEC).model.eval().requires_grad_(False)
    q = codec.quantizer
    tables = CodeTables.from_quantizer(q)
    torch.manual_seed(cfg["seed"])
    first_head = DepthHead("conditioned").to(device)
    heads = torch.nn.ModuleDict()
    for name, recipe in recipes.items():
        head = copy.deepcopy(first_head)
        head.mode = recipe["mode"]
        heads[name] = head
    opt = torch.optim.AdamW(heads.parameters(), lr=4e-4)
    settings = {
        "design": file_hash(design),
        "parent": file_hash(p),
        "codec": file_hash(CODEC),
        "training_manifests": manifests,
        "banks": banks,
        "seed": cfg["seed"],
        "trainable_per_arm": sum(t.numel() for t in first_head.parameters()),
        "trainer": file_hash(Path(__file__)),
        "depth": file_hash(ROOT / "code/codec_depth.py"),
        "renderer": file_hash(ROOT / "code/voice.py"),
        "pitch_loss": file_hash(ROOT / "code/paired_voice.py"),
        "device": device,
    }
    pairs, by_sign, contrasts, times, rooms, unknown = sample_pools(groups)
    for name in recipes:
        (run / name / "training").mkdir(parents=True, exist_ok=True)
    last = run / "last.pt"
    done, history = 0, []
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError(
                "Resume requires identical source, recipe and training assets"
            )
        heads.load_state_dict(saved["heads"])
        opt.load_state_dict(saved["optimizer"])
        done, history = saved["step"], saved["history"]
    if any(
        not (run / name / "training" / f"voice-step-{s:06d}.pt").is_file()
        for s in cfg["snapshots"]
        if s <= done
        for name in recipes
    ):
        raise ValueError("Inference snapshot missing from committed training state")

    def progress(step):
        tmp = run / "fit.tmp"
        write_json(
            tmp, {"settings": settings, "completed_steps": step, "history": history}
        )
        tmp.replace(run / "fit.json")

    progress(done)
    sums = torch.zeros((len(recipes), 2), device=device)
    for step in range(done + 1, cfg["steps"] + 1):
        rng = random.Random(cfg["seed"] + step)
        wave_step = step % 8 == 0
        pair = rng.choice(by_sign[(step // 8) % 2] if wave_step else pairs)
        rows = [
            *pair,
            rng.choice(rooms),
            rng.choice(times),
            *rng.sample(groups["train-carriers"], 2),
            rng.choice(groups["train-rich" if step % 2 else "train-clauses"]),
            unknown if wave_step else rng.choice(groups["train"]),
        ]
        with torch.no_grad():
            phones, dur, latent, codes, lengths, nframes = prepare_batch(rows, device)
            state, _, _ = base.timings(phones, lengths)
            z, _, mask = base.generate(state, dur.float(), nframes)
            raw = (z * base.std + base.mean).transpose(1, 2).contiguous()
            projected = base.acoustic_projection(z, raw, mask, q).transpose(1, 2)
            first = q.rvq_first.encode(raw)[:, 0]
            target = q.rvq_rest.input_proj(latent.transpose(1, 2)).transpose(1, 2)
            reference_sum = sum(
                book[codes[:, :, i + 1]] for i, book in enumerate(tables.acoustic)
            )
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 4e-5 + 1.8e-4 * (
            1 + math.cos(math.pi * step / cfg["steps"])
        )
        for i, name in enumerate(recipes):
            loss, ce = objective(
                heads[name],
                (z, projected, first, target, codes, mask, nframes, reference_sum),
                tables,
                codec,
                classification=recipes[name]["classification"],
                spectral_weight=recipes[name]["spectral"],
                contrast=contrasts[pair[0]["text"][:-1]] if wave_step else None,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                heads[name].parameters(), 1, error_if_nonfinite=True
            )
            sums[i] += torch.stack((loss, ce)).detach()
        opt.step()
        if step % cfg["save_every"] == 0:
            avg = (sums / cfg["save_every"]).tolist()
            history.append(
                {
                    "step": step,
                    **{
                        name: {"loss": avg[i][0], "code_ce": avg[i][1]}
                        for i, name in enumerate(recipes)
                    },
                }
            )
            sums.zero_()
            if step in cfg["snapshots"]:
                for name in recipes:
                    weights = {
                        **original["weights"],
                        **{
                            "depth." + k: v for k, v in heads[name].state_dict().items()
                        },
                    }
                    atomic_save(
                        {
                            **original,
                            "weights": weights,
                            "depth_mode": heads[name].mode,
                            "depth_steps": step,
                            "depth_parent": settings["parent"],
                        },
                        run / name / "training" / f"voice-step-{step:06d}.pt",
                    )
            atomic_save(
                {
                    "step": step,
                    "settings": settings,
                    "history": history,
                    "heads": heads.state_dict(),
                    "optimizer": opt.state_dict(),
                },
                last,
            )
            progress(step)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--loss-balance", action="store_true")
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args.run, args.device, loss_balance=args.loss_balance)
