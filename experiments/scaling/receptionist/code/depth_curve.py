"""Measure calibration convergence at the four fixed acoustic-depth snapshots."""

import argparse
from pathlib import Path

import torch

from src.admission import file_hash

from .acoustic_code_fit import targets
from .carrier_data import DEPTH, LOSS_BALANCE
from .clause_data import FOLDER
from .codec_depth import CodeTables, DepthHead
from .corpus import ROOT, WORK, write_json
from .depth_fit import ARMS
from .listener_review import read
from .voice import Speaker, prepare_batch


@torch.inference_mode()
def score(run, step, device, *, loss_balance=False):
    cfg = read(LOSS_BALANCE if loss_balance else DEPTH)
    if step not in [0, *cfg["snapshots"]]:
        raise ValueError("Expected a registered snapshot")
    parent = Path(cfg["parent"])
    if file_hash(parent) != cfg["parent_sha256"]:
        raise ValueError("Parent checkpoint changed")
    speaker = Speaker(parent, device)
    q = speaker.codec.model.quantizer
    tables = CodeTables.from_quantizer(q)
    modes = tuple(cfg.get("arms", ARMS)) if step else ("parent",)
    heads = {}
    weights = {}
    for name in modes:
        if step:
            path = run / name / "training" / f"voice-step-{step:06d}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            mode = cfg["arms"][name]["mode"] if loss_balance else name
            if (state["depth_mode"], state["depth_parent"], state["depth_steps"]) != (
                mode,
                cfg["parent_sha256"],
                step,
            ):
                raise ValueError("Incompatible acoustic snapshot")
            head = DepthHead(mode)
            head.load_state_dict(
                {
                    k.removeprefix("depth."): v
                    for k, v in state["weights"].items()
                    if k.startswith("depth.")
                }
            )
        else:
            path = parent
            head = DepthHead("conditioned")
        heads[name] = head.to(device).eval()
        weights[name] = file_hash(path)
    split = "calibration-intonation"
    groups, manifests = targets((split,))
    bank_hash = file_hash(WORK / FOLDER / split / "codec.pt")
    if (
        bank_hash
        != read(ROOT / "results/intonation-targets.json")["splits"][split][
            "target_sha256"
        ]
    ):
        raise ValueError("Calibration target bank changed")
    samples = groups[split]
    aggregate = {k: torch.zeros(3, device=device, dtype=torch.float64) for k in modes}
    frames = 0
    initial_differences = 0
    target_energy = 0
    for i in range(0, len(samples), 8):
        phones, dur, latent, codes, lengths, nframes = prepare_batch(
            samples[i : i + 8], device
        )
        state, _, _ = speaker.model.timings(phones, lengths)
        z, _, mask = speaker.model.generate(state, dur.float(), nframes)
        raw = (z * speaker.model.std + speaker.model.mean).transpose(1, 2).contiguous()
        projected = speaker.model.acoustic_projection(z, raw, mask, q).transpose(1, 2)
        first = q.rvq_first.encode(raw)[:, 0]
        reference = q.rvq_rest.input_proj(latent.transpose(1, 2)).transpose(1, 2)
        expected = sum(
            book[codes[:, :, k + 1]] for k, book in enumerate(tables.acoustic)
        )
        n = mask.sum().item()
        frames += n
        target_energy += expected[mask].square().sum().item()
        for name, head in heads.items():
            ids, ce, emb = head(
                z, projected, first, tables, reference=reference, valid=mask
            )
            same_code = (
                (ids.transpose(1, 2) == codes[:, :, 1:]) & mask[:, :, None]
            ).sum()
            error = (emb[mask] - expected[mask]).square().sum()
            aggregate[name] += torch.stack((ce * n, same_code, error))
            if step == 0:
                native = q.rvq_rest.vq.encode(
                    projected.transpose(1, 2), n_q=q.rvq_rest.n_q
                ).permute(1, 2, 0)
                initial_differences += (
                    ((ids.transpose(1, 2) != native) & mask[:, :, None]).sum().item()
                )
    scores = {}
    for name, a in aggregate.items():
        ce, hits, error = a.tolist()
        scores[name] = {
            "weight": weights[name],
            "own_prefix_cross_entropy": ce / frames,
            "exact_reference_code_fraction": hits / (7 * frames),
            "relative_rms_reference_embedding_error": (error / target_energy) ** 0.5,
        }
    report = {
        "step": step,
        "utterances": len(samples),
        "valid_frames": frames,
        "manifest": manifests[split],
        "target_bank": bank_hash,
        "scores": scores,
    }
    if step == 0:
        report["native_vs_zero_correction_different_ids"] = initial_differences
    write_json(run / f"curve-{step:06d}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("step", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--loss-balance", action="store_true")
    a = p.parse_args()
    score(a.run, a.step, a.device, loss_balance=a.loss_balance)
