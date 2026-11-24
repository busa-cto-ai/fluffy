"""Optional offline frozen Mimi check for preparation, causal framing and WAV replay."""

import argparse
import json
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from src.codec import FRAME, RATE, MimiCodec
from src.fixtures import ROOT, sample
from src.prepare import _encode_pairs
from src.replay import load_policy, replay_session


def audit():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        n = FRAME * 4 + 103
        t = np.arange(n) / RATE
        for name, hz in (("user", 330), ("assistant", 550)):
            pcm = np.rint(6000 * np.sin(2 * np.pi * hz * t)).astype("<i2")
            with wave.open(str(root / f"{name}.wav"), "wb") as writer:
                writer.setparams((1, 2, RATE, 0, "NONE", "PCM"))
                writer.writeframes(pcm.tobytes())
        s = sample()
        manifest = {
            "session_id": "codec-check",
            "user_wav": "user.wav",
            "assistant_wav": "assistant.wav",
            "speech_intervals": [[0, 2], [3, 5]],
            "actions": [],
            "events": [{"kind": "revision", "tick": 2}],
            "role": s["role"],
            "pack": s["pack"],
        }
        prepared = root / "data"
        prepared.mkdir()
        # These generated tones exercise partial-frame handling outside the speech corpus.
        _encode_pairs([manifest], root, prepared, "cpu")
        shard = torch.load(prepared / "session-000000.pt", weights_only=True)
        assert shard["user"].shape == shard["assistant"].shape == (5, 8)
        assert (shard["user"] != shard["assistant"]).any() and shard[
            "active"
        ].tolist() == [True, True, False, True, True]
        replay_dir = root / "replay"
        replay_dir.mkdir()
        args = SimpleNamespace(
            checkpoint=None,
            device="cpu",
            pack=ROOT / "datasets/catalog.json",
            role=s["role"]["instruction"],
            concepts=s["role"]["concepts"],
            input=root / "user.wav",
            out=replay_dir,
            paced=False,
            revision_tick=[2],
        )
        replay_session(args, load_policy(args), MimiCodec("cpu"))
        stats = json.loads((replay_dir / "report.json").read_text())
        with wave.open(str(replay_dir / "output.wav")) as f:
            assert f.getparams()[:4] == (1, 2, RATE, n)
            pcm = np.frombuffer(f.readframes(n), dtype="<i2")
            assert not pcm[2 * FRAME + 120 : 3 * FRAME].any()
        return {
            "input": "two synthetic mono tones",
            "samples_per_track": n,
            "prepared_track_shape": list(shard["user"].shape),
            "output_samples": n,
            "scripted_mute_tick": 2,
            "output_silent_after_fade": True,
            "optimizer_steps": 0,
            **{
                k: stats[k]
                for k in (
                    "untrained",
                    "frames",
                    "period_ms",
                    "processing_over_period",
                    "max_processing_ms",
                    "codec",
                )
            },
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    text = json.dumps(audit(), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as f:
            f.write(text)
    print(text, end="")
