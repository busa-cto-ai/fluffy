"""Measure the pitch contrast actually carried by the frozen codec training targets."""

import argparse
import json
from pathlib import Path

import torch

from src.admission import file_hash
from src.codec import MimiCodec

from .clause_data import FOLDER
from .corpus import WORK, write_json
from .prosody_pairs import terminal_movement
from .voice import CODEC, Speaker, read_pcm


@torch.inference_mode()
def check(voice, out, device):
    codec = MimiCodec(device, weights=CODEC)
    speaker = Speaker(voice, device, codec=codec)
    report = {}
    for split in ("train-intonation", "calibration-intonation"):
        root = WORK / FOLDER / split
        manifest = root / "manifest.json"
        rows = {r["text"]: r for r in json.loads(manifest.read_text())}
        bank = torch.load(root / "codec.pt", weights_only=True)
        if bank["manifest"] != file_hash(manifest):
            raise ValueError("Wrong target inventory")
        pairs = {}
        for sample in bank["samples"]:
            text = sample["text"]
            saved = rows[text]
            ref = root / saved["wav"]
            assert (
                file_hash(ref) == saved["sha256"]
                and speaker.phones(text) == saved["phones"]
            )
            # Decode exactly the batched training code IDs. Each utterance starts with fresh state.
            codes = sample["codes"].T[None].contiguous().to(device)
            pcm = (
                codec.model.decode(codes)
                .flatten()
                .mul(32768)
                .round()
                .clamp(-32768, 32767)
                .short()
                .cpu()
                .numpy()
            )
            values = {
                "clean": terminal_movement(read_pcm(ref)),
                "codec": terminal_movement(pcm),
            }
            if split == "calibration-intonation":
                generated = torch.cat(list(speaker.chunks(text))).numpy()
                values["parent"] = terminal_movement(generated)
            pairs.setdefault(text[:-1], {})[text[-1]] = values
        outcomes = []
        for words, pair in pairs.items():
            a, b = pair["?"], pair["."]
            diffs = {
                k: a[k] - b[k] if a[k] is not None and b[k] is not None else None
                for k in a
            }
            r, c = diffs["clean"], diffs["codec"]
            qualifies = (
                r is not None
                and c is not None
                and min(abs(r), abs(c)) >= 1
                and r * c > 0
            )
            outcomes.append({"words": words, "contrast": diffs, "qualified": qualifies})
        subset = [r["contrast"] for r in outcomes if r["qualified"]]
        summary = {
            "pairs": len(pairs),
            "qualified": len(subset),
            "question_more_rising": sum(v["codec"] > 0 for v in subset),
            "question_more_falling": sum(v["codec"] < 0 for v in subset),
            "target_sha256": file_hash(root / "codec.pt"),
            "audio_manifest_sha256": file_hash(manifest),
        }
        if split == "calibration-intonation":
            measured = [v for v in subset if v["parent"] is not None]
            summary.update(
                parent_measurable=len(measured),
                parent_correct_direction=sum(
                    v["parent"] * v["codec"] > 0 for v in measured
                ),
            )
        trace = out.parent / (split + "-contrasts.json")
        write_json(trace, outcomes)
        summary["trace_sha256"] = file_hash(trace)
        report[split] = summary
    write_json(
        out,
        {
            "voice_sha256": file_hash(voice),
            "codec_sha256": file_hash(CODEC),
            "reference": "kokoro-v1.0/af_heart",
            "splits": report,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("voice", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    check(a.voice, a.out, a.device)
