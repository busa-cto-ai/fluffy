"""Deterministic synthetic codec trajectories for tensor and checkpoint wiring."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
CODEC = "kyutai/moshiko-pytorch-bf16@2bfc9ae6e89079a5cc7ed2a68436010d91a3d289/tokenizer-e351c8d8-checkpoint125.safetensors"


def sample():
    pack = json.loads((ROOT / "datasets/fluffy/catalog.json").read_text())
    g = torch.Generator().manual_seed(41)
    n = 36
    actions = [
        {"tick": 1, "id": 1, "revision": 0, "op": "SEARCH", "query": "access"},
        {"tick": 5, "id": 2, "revision": 0, "op": "SEARCH", "query": "access guide"},
        {
            "tick": 9,
            "id": 3,
            "revision": 0,
            "op": "READ",
            "generation": 0,
            "source": "notes",
            "version": 2,
            "section": "exceptions",
        },
        {
            "tick": 14,
            "id": 4,
            "revision": 0,
            "op": "READ",
            "generation": 1,
            "source": "guide",
            "version": 1,
            "section": "overview",
        },
        {"tick": 23, "id": 5, "revision": 1, "op": "SEARCH", "query": "access changes"},
        {
            "tick": 28,
            "id": 6,
            "revision": 1,
            "op": "READ",
            "generation": 0,
            "source": "notes",
            "version": 2,
            "section": "overview",
        },
    ]
    events = []
    for a in actions:
        events.extend(
            [
                {"kind": "decoded", "tick": a["tick"] + 1, "id": a["id"]},
                {"kind": "complete", "tick": a["tick"] + 3, "id": a["id"], "ttl": 25},
            ]
        )
    events.extend(
        [
            {
                "kind": "pin",
                "tick": 13,
                "identity": ["library", "notes", 2, "exceptions"],
                "valid_until": 80,
            },
            {"kind": "revision", "tick": 20},
            {
                "kind": "role",
                "tick": 26,
                "role": {
                    "version": 2,
                    "instruction": "Explain the options.",
                    "concepts": "Use short answers.",
                },
            },
        ]
    )
    active = torch.arange(n) % 3 != 0
    active[20] = False
    return {
        "session_id": "context",
        "pack": pack,
        "role": {
            "version": 1,
            "instruction": "Be a librarian.",
            "concepts": "Compare the available choices.",
        },
        "codec": CODEC,
        "user": torch.randint(2048, (n, 8), generator=g, dtype=torch.int16),
        "assistant": torch.randint(2048, (n, 8), generator=g, dtype=torch.int16),
        "active": active,
        "actions": actions,
        "events": events,
    }


def write_shards(samples, out):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, s in enumerate(samples):
        path = out / f"session-{i:06d}.pt"
        torch.save(s, path)
        rows.append(
            {
                "session_id": s["session_id"],
                "ticks": len(s["user"]),
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    (out / "index.json").write_text(
        json.dumps({"codec": CODEC, "sessions": rows}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    write_shards([sample()], p.parse_args().out)
