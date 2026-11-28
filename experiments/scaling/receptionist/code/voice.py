"""Single-voice phoneme durations and contextual acoustic prediction through frozen Mimi."""

import argparse
import json
import math
import wave
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from src.admission import file_hash
from src.codec import FRAME, RATE, MimiCodec

from .admission import SPEECH_FOLDERS, verify_rows
from .corpus import WORK, write_json
from .teacher import VOICE, phone_ids
from .voice_curriculum import rich_items
from .voice_text import UNKNOWN, phrases

CODEC = Path("models/weights/b4-handbook-v1/mimi.safetensors")


def read_pcm(path):
    with wave.open(str(path)) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, RATE)
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")


@torch.inference_mode()
def targets(split, codec, speech_folder="speech"):
    root = WORK / speech_folder / split
    rows = json.loads((root / "manifest.json").read_text())
    verify_rows(split, "target_voice", rows, speech_folder=speech_folder)
    if split == "train-phrase-coverage":
        from .voice_phrase_coverage import scripts

        expected = sorted(scripts()[split])
    elif split == "train-carriers":
        from .carrier_data import inventories

        expected = sorted(inventories()[split])
    elif split in ("train-intonation", "calibration-intonation"):
        from .intonation_data import scripts

        expected = scripts()[0][split]
    elif split in ("train-clauses", "calibration-clauses"):
        from .clause_data import texts

        expected = texts(split)
    elif split == "train-rich":
        expected = [text for text, _ in rich_items()]
    else:
        expected = sorted(set(phrases(split)))
    if sorted(r["text"] for r in rows) != expected:
        raise ValueError(f"Unexpected acoustic scripts in {split}")
    samples = []
    for i in range(0, len(rows), 8):
        batch = rows[i : i + 8]
        waves = []
        lengths = []
        for r in batch:
            path = root / r["wav"]
            assert (
                r["voice"] == VOICE
                and r["language"] == "en"
                and r["split"] == split
                and file_hash(path) == r["sha256"]
            )
            length = math.ceil(sum(r["durations"]) * 600 / FRAME) + 2
            pcm = read_pcm(path)
            assert not pcm[-RATE // 2 :].any()
            waves.append(
                torch.from_numpy(pcm[: length * FRAME].astype(np.float32) / 32768)
            )
            lengths.append(length)
        x = pad_sequence(waves, batch_first=True).to(codec.device)
        raw = codec.model.encode_to_latent(x[:, None], quantize=False)
        codes = codec.model.quantizer.encode(raw)
        for j, (row, n) in enumerate(zip(batch, lengths, strict=True)):
            samples.append(
                {
                    "text": row["text"],
                    "phones": torch.tensor(row["phones"]),
                    "durations": torch.tensor(row["durations"]),
                    "latent": raw[j, :, :n].T.cpu().float().clone(),
                    "codes": codes[j, :, :n].T.cpu().clone(),
                }
            )
    torch.save(
        {"samples": samples, "manifest": file_hash(root / "manifest.json")},
        root / "codec.tmp",
    )
    (root / "codec.tmp").replace(root / "codec.pt")


class AcousticRenderer(nn.Module):
    def __init__(
        self,
        dim=192,
        *,
        timing_residual=False,
        acoustic_residual=False,
        depth_mode=None,
    ):
        super().__init__()
        self.phone = nn.Embedding(256, dim)
        self.pos = nn.Embedding(256, dim)
        self.context = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                dim,
                4,
                4 * dim,
                dropout=0.03,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            3,
            enable_nested_tensor=False,
        )
        self.duration = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        self.timing_residual = None
        if timing_residual:
            self.timing_residual = nn.Sequential(
                nn.Conv1d(dim, 64, 9, padding=4), nn.GELU(), nn.Conv1d(64, 1, 1)
            )
            nn.init.zeros_(self.timing_residual[-1].weight)
            nn.init.zeros_(self.timing_residual[-1].bias)
        self.phase = nn.Linear(2, dim)
        self.frame = nn.Linear(4 * dim, dim)
        self.acoustic = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                dim,
                4,
                4 * dim,
                dropout=0.03,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            ),
            3,
            enable_nested_tensor=False,
        )
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 512))
        self.semantic = nn.Linear(dim, 2048)
        self.register_buffer("mean", torch.zeros(512))
        self.register_buffer("std", torch.ones(512))
        self.acoustic_residual = None
        if acoustic_residual:
            self.acoustic_residual = nn.Sequential(
                nn.Conv1d(512, dim, 3, padding=1),
                nn.GELU(),
                nn.Conv1d(dim, 256, 1),
            )
            nn.init.zeros_(self.acoustic_residual[-1].weight)
            nn.init.zeros_(self.acoustic_residual[-1].bias)

        self.depth = None
        if depth_mode is not None:
            from .codec_depth import DepthHead

            if not acoustic_residual:
                raise ValueError("A depth checkpoint requires the acoustic projection")
            self.depth = DepthHead(depth_mode)

    def acoustic_projection(self, z, raw, valid, quantizer):
        frames = z.masked_fill(~valid[:, :, None], 0).transpose(1, 2)
        return quantizer.rvq_rest.input_proj(raw) + self.acoustic_residual(frames)

    def timings(self, phones, lengths):
        pos = torch.arange(phones.size(1), device=phones.device)
        valid = pos[None] < lengths[:, None]
        state = self.context(
            self.phone(phones) + 0.12 * self.pos(pos)[None], src_key_padding_mask=~valid
        )
        logdur = self.duration(state).squeeze(-1)
        if self.timing_residual is not None:
            hidden = state.masked_fill(~valid[:, :, None], 0)
            logdur = logdur + self.timing_residual(hidden.transpose(1, 2)).squeeze(1)
        return state, logdur, valid

    def generate(self, state, dur, nframes):
        # Four points per 80 ms frame retain within-frame phone transitions.
        pos = torch.arange(int(nframes.max()) * 4, device=state.device)
        point = (pos + 0.5) * FRAME / (600 * 4)
        ends = dur.cumsum(1)
        idx = torch.searchsorted(
            ends, point.expand(len(dur), -1).contiguous(), right=True
        )
        idx = idx.minimum((dur > 0).sum(1)[:, None] - 1)
        after = ends.gather(1, idx)
        duration = dur.gather(1, idx).clamp_min(1)
        phase = ((point - after) / duration).clamp(-1, 1)
        h = state.gather(1, idx[:, :, None].expand(-1, -1, state.size(-1)))
        h += self.phase(torch.stack([phase, duration.log1p() / 4], -1))
        h = self.frame(h.reshape(len(h), -1, 4 * h.size(-1)))
        t = torch.arange(h.size(1), device=h.device)
        valid = t[None] < nframes[:, None]
        h = self.acoustic(h + 0.08 * self.pos(t)[None], src_key_padding_mask=~valid)
        return self.out(h), self.semantic(h), valid

    @torch.inference_mode()
    def audio_codes(self, phones, codec):
        phones = torch.tensor(phones, device=self.mean.device)[None]
        state, logdur, valid = self.timings(
            phones, torch.tensor([phones.size(1)], device=phones.device)
        )
        dur = logdur.exp().round().clamp(1, 40) * valid
        return self.codes_from_timing(state, dur, codec)

    @torch.inference_mode()
    def codes_from_timing(self, state, dur, codec):
        nframes = (dur.sum(1) * 600 / FRAME).ceil().long() + 2
        z, _, valid = self.generate(state, dur, nframes)
        raw = (z * self.std + self.mean).transpose(1, 2).contiguous()
        quantizer = codec.model.quantizer
        if self.acoustic_residual is None:
            return quantizer.encode(raw)
        first = quantizer.rvq_first.encode(raw)
        projected = self.acoustic_projection(z, raw, valid, quantizer)
        rest = quantizer.rvq_rest
        if self.depth is None:
            acoustic = rest.vq.encode(projected, n_q=rest.n_q).transpose(0, 1)
        else:
            from .codec_depth import CodeTables

            acoustic = self.depth(
                z,
                projected.transpose(1, 2),
                first[:, 0],
                CodeTables.from_quantizer(quantizer),
            )
        return torch.cat((first, acoustic), dim=1)


def prepare_batch(rows, device):
    padded = lambda key: pad_sequence([r[key] for r in rows], batch_first=True).to(
        device
    )
    return (
        padded("phones"),
        padded("durations"),
        padded("latent"),
        padded("codes"),
        torch.tensor([len(r["phones"]) for r in rows], device=device),
        torch.tensor([len(r["latent"]) for r in rows], device=device),
    )


def objectives(model, args):
    phones, dur, z, codes, lengths, nframes = args
    state, logdur, pvalid = model.timings(phones, lengths)
    out, semantic, mask = model.generate(state, dur.float(), nframes)
    target = (z - model.mean) / model.std
    mse = (out[mask] - target[mask]).square().mean()
    loss = (
        mse
        + 0.12 * F.cross_entropy(semantic[mask], codes[:, :, 0][mask])
        + 0.55 * F.mse_loss(logdur[pvalid], dur[pvalid].float().log())
    )
    return loss


def fit(out, device, steps, *, rich=False, parent=None, speech_folder="speech"):
    torch.manual_seed(243)
    torch.set_float32_matmul_precision("high")
    root = WORK / speech_folder

    def load(split):
        saved = torch.load(root / split / "codec.pt", weights_only=True)
        assert saved["manifest"] == file_hash(root / split / "manifest.json")
        return saved["samples"]

    rows = load("train")
    extra = load("train-rich") if rich else []
    dev = load("development")
    unknown = next(i for i, r in enumerate(rows) if r["text"] == UNKNOWN)
    if parent:
        saved = torch.load(parent, map_location="cpu", weights_only=True)
        if saved["voice"] != VOICE or saved["language"] != "en":
            raise ValueError("Unexpected parent renderer")
        model = AcousticRenderer(
            timing_residual=saved.get("timing_residual", False)
        ).to(device)
        model.load_state_dict(saved["weights"])
    else:
        model = AcousticRenderer().to(device)
        all_z = torch.cat([r["latent"] for r in rows + extra]).to(device)
        model.mean.copy_(all_z.mean(0))
        model.std.copy_(all_z.std(0).clamp_min(0.01))
    max_lr = 0.00025 if parent else 0.0005
    opt = torch.optim.AdamW(model.parameters(), lr=max_lr)
    lexicon = json.loads(
        (
            root
            / (
                "train-rich/lexicon.json"
                if rich and speech_folder == "speech"
                else "lexicon.json"
            )
        ).read_text()
    )
    manifests = {
        split: file_hash(root / split / "manifest.json")
        for split in (["train", "train-rich"] if rich else ["train"])
    }
    parent_hash = file_hash(parent) if parent else None
    floor_lr = 0.000025 if parent else 0.00006
    out.mkdir(parents=True, exist_ok=False)
    history = []
    best = float("inf")
    for step in range(1, steps + 1):
        ids = torch.randint(len(rows), (12 if rich else 32,)).tolist()
        if step % 2 == 0:
            ids[0] = unknown
        batch = [rows[i] for i in ids]
        if rich:
            batch.extend(extra[i] for i in torch.randint(len(extra), (20,)).tolist())
        model.train()
        loss = objectives(model, prepare_batch(batch, device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        opt.param_groups[0]["lr"] = (
            floor_lr + (max_lr - floor_lr) * (1 + math.cos(math.pi * step / steps)) / 2
        )
        if step % 250 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                losses = [
                    float(objectives(model, prepare_batch(dev[i : i + 32], device)))
                    for i in range(0, len(dev), 32)
                ]
            score = sum(losses) / len(losses)
            history.append({"step": step, "development_loss": score})
            print(history[-1], flush=True)
            if score < best:
                best = score
                torch.save(
                    {
                        "weights": model.state_dict(),
                        "timing_residual": model.timing_residual is not None,
                        "voice": VOICE,
                        "language": "en",
                        "step": step,
                        "lexicon": lexicon,
                        "parent_sha256": parent_hash,
                    },
                    out / "voice.tmp",
                )
                (out / "voice.tmp").replace(out / "voice.pt")
            write_json(
                out / "fit.json",
                {
                    "history": history,
                    "seed": 243,
                    "train_phrases": len(rows) + len(extra),
                    "training_manifests": manifests,
                    "parent_sha256": parent_hash,
                    "development_phrases": len(dev),
                    "training_manifest": file_hash(root / "train/manifest.json"),
                },
            )


class Speaker:
    def __init__(self, path, device, codec=None, *, codec_weights=CODEC):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["voice"] != VOICE or saved["language"] != "en":
            raise ValueError("Unexpected voice")
        self.model = (
            AcousticRenderer(
                timing_residual=saved.get("timing_residual", False),
                acoustic_residual=saved.get("acoustic_residual", False),
                depth_mode=saved.get("depth_mode"),
            )
            .eval()
            .to(device)
        )
        self.model.load_state_dict(saved["weights"])
        self.lexicon = saved["lexicon"]
        self.codec = codec or MimiCodec(device, weights=codec_weights)

    def phones(self, text):
        return phone_ids(text, self.lexicon)

    def prepare(self, text):
        return self.model.audio_codes(self.phones(text), self.codec)

    def decode(self, codes):
        with torch.inference_mode(), self.codec.stream():
            for frame in codes.split(1, -1):
                pcm = self.codec.model.decode(frame).flatten()
                yield pcm.mul(32768).round().clamp(-32768, 32767).short().cpu()
        for _ in range(7):
            yield torch.zeros(FRAME, dtype=torch.int16)

    def chunks(self, text):
        yield from self.decode(self.prepare(text))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["encode", "fit"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--rich",
        action="store_true",
        help="Include the single-voice prosody curriculum in a fit, or encode only that additional split.",
    )
    p.add_argument("--parent", type=Path)
    p.add_argument(
        "--encode-split",
        choices=(
            "train-clauses",
            "train-phrase-coverage",
            "calibration-clauses",
            "train-intonation",
            "calibration-intonation",
        ),
    )
    p.add_argument("--speech-folder", choices=SPEECH_FOLDERS, default="speech")
    a = p.parse_args()
    if a.encode_split and (a.command != "encode" or a.rich):
        p.error("--encode-split requires encode and selects one inventory")
    if a.command == "fit":
        fit(
            a.out,
            a.device,
            a.steps,
            rich=a.rich,
            parent=a.parent,
            speech_folder=a.speech_folder,
        )
    else:
        codec = MimiCodec(a.device, weights=CODEC)
        splits = (
            (a.encode_split,)
            if a.encode_split
            else (("train-rich",) if a.rich else ("train", "development"))
        )
        for split in splits:
            targets(split, codec, a.speech_folder)
