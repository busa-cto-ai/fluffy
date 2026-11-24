"""Exercise stage handoff, resume and indexed storage with no weight updates."""

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch

from src import train_stage
from src.admission import Admission
from src.budget import budget
from src.fixtures import CODEC
from src.model import Config
from src.shards import Corpus, write_shards
from src.stages import STAGES

from .scaling import raw_records


def audit(root):
    c = Config(width=32, embedding=16, memory=12, layers=1, window=5)
    config = root / "config.json"
    config.write_text(json.dumps(vars(c)))
    parent = None
    for stage in STAGES:
        train, val, out = (root / stage / name for name in ("train", "val", "run"))
        raw = raw_records(stage)
        for dest, rows in ((train, raw), (val, raw[:1])):
            samples = [
                r
                | {
                    "group": f"{dest.name}-{i}",
                    "session_id": f"{dest.name}-{i}",
                    "codec": CODEC,
                }
                for i, r in enumerate(rows)
            ]
            write_shards(samples, dest, 1000)
        # Supply a test-only review of these exact random tensors for the I/O audit.
        fixture_rows = {
            split: [(r["session_id"], r["sha256"]) for _, r in Corpus([dest]).entries]
            for split, dest in (("train", train), ("development", val))
        }
        assert Corpus([train])[0]["session_id"] == "train-0"
        assert budget([train], 1, 2, 1, 1, None)["steps"] == 2
        args = [
            "train_stage",
            "--config",
            str(config),
            "--train-data",
            str(train),
            "--val-data",
            str(val),
            "--out",
            str(out),
            "--stage",
            stage,
            "--steps",
            "2",
            "--batch",
            "2",
            "--chunk",
            "8",
            "--device",
            "cpu",
        ]
        if stage == "continuation":
            vocab = root / "words.json"
            vocab.write_text(json.dumps(["<unk>", "hello"]))
            args += ["--vocab", str(vocab)]

        def check_fixtures(rows, split, kind, expected=fixture_rows):
            assert [(r["session_id"], r["sha256"]) for r in rows] == expected[split]

        def invoke(extra, args=args):
            with (
                patch.object(sys, "argv", [*args, *extra]),
                patch.object(Admission, "codec", side_effect=check_fixtures),
            ):
                train_stage.main()

        # Capture stepped optimizer state without touching a policy parameter.
        def fake_step(optimizer):
            p = optimizer.param_groups[0]["params"][0]
            s = optimizer.state[p]
            s["step"] = s.get("step", torch.zeros(())) + 1

        with patch.object(torch.optim.AdamW, "step", fake_step):
            invoke(["--stop-after", "1"] + (["--init", str(parent)] if parent else []))
            first = torch.load(out / "last.pt", weights_only=True)
            invoke(["--resume"])
        last = torch.load(out / "last.pt", weights_only=True)
        assert first["cursor"] == 2 and last["cursor"] == 4 and last["step"] == 2
        assert next(iter(last["optimizer"]["state"].values()))["step"].item() == 2
        assert last["ticks"] == sum(row["ticks"] for _, row in Corpus([train]).entries)
        assert (out / "best.pt").is_file()
        if parent:
            assert first["parent"]["sha256"] == train_stage.fingerprint(parent)
            prior = torch.load(parent, weights_only=True)
            for k, v in first["policy"].items():
                assert torch.equal(v, prior["policy"][k])
        parent = out / "last.pt"
    corpus = Corpus([train])
    base, row = corpus.entries[0]
    with (base / row["file"]).open("r+b") as f:
        f.seek(row["offset"])
        f.write(b"!")
    try:
        corpus[0]
    except ValueError as e:
        assert "Changed session" in str(e)
    else:
        raise AssertionError("Corrupt shard was accepted")
    return {
        "checked_stages": list(STAGES),
        "checkpoint_resume": True,
        "warm_start_links": 4,
        "corruption_rejected": True,
        "real_optimizer_steps": 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(audit(Path(d))))
