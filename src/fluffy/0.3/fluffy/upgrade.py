"""Import the shared v0.2 weights for a matched v0.3 experiment."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from .evidence import ENCODER_ID
from .fixtures import CODEC
from .model import Config, Policy
from .train_stage import atom_save, fingerprint


def upgrade(source, out, seed):
    saved = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    origin = saved["provenance"]
    if origin.get("architecture") != "fluffy-0.2" or origin.get("codec") != CODEC:
        raise ValueError("Expected a Fluffy 0.2 policy with the same Mimi codec")
    config = Config(**origin["config"])
    torch.manual_seed(seed)
    model = Policy(config)
    state = model.state_dict()
    shared = {name for name in state if not name.startswith("text.passage_encoder.")}
    old = saved["policy"]
    if set(old) != shared | {"text.passage_kv.weight", "text.passage_kv.bias"}:
        raise ValueError("Unexpected v0.2 state dictionary")
    state.update({name: old[name] for name in shared})
    model.load_state_dict(state, strict=True)
    provenance = {
        "architecture": "fluffy-0.3",
        "evidence_encoder": ENCODER_ID,
        "config": asdict(config),
        "codec": CODEC,
        "stage": "upgrade",
        "initialization_seed": seed,
        "parent_sha256": fingerprint(source),
        "parent_step": saved["step"],
    }
    out.mkdir(parents=True, exist_ok=False)
    atom_save(
        out / "policy.pt",
        {"provenance": provenance, "step": 0, "policy": model.state_dict()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=71)
    a = p.parse_args()
    upgrade(a.checkpoint, a.out, a.seed)
