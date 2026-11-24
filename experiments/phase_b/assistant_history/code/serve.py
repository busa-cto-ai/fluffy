"""Load the saved B1 adapter into Kyutai's local microphone server."""
import argparse
import hashlib
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from moshi.models import loaders

from experiments.phase_a.mimi_codec.code.codec import REPO, REVISION, WEIGHTS
from experiments.phase_b.voice_adaptation.code.run import CONTEXT, apply_adapter, weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--port", type=int, default=8999)
    args = parser.parse_args()
    adapter = torch.load(args.adapter, map_location="cpu", weights_only=True)
    digest = hashlib.sha256(args.adapter.read_bytes()).hexdigest()
    load_base = loaders.get_moshi_lm

    def load_adapted(*positional, **kwargs):
        model = load_base(*positional, **kwargs, lm_kwargs_overrides={"context": CONTEXT})
        apply_adapter(model, adapter)
        print(f"Loaded {REPO}@{REVISION}, {args.adapter.name} sha256={digest}, "
              f"context={CONTEXT}, device={model.device}", flush=True)
        return model

    command = ["moshi.server", "--host", "127.0.0.1", "--port", str(args.port),
               "--hf-repo", REPO, "--moshi-weight", weight("model.safetensors"),
               "--mimi-weight", weight(WEIGHTS), "--tokenizer", weight("tokenizer_spm_32k_3.model")]
    # Moshi 0.2.13 starts its CLI on import. Inject the adapter at its model load
    # boundary so the browser protocol, CUDA warmup and audio scheduler stay upstream.
    with patch.object(loaders, "get_moshi_lm", load_adapted), patch.object(sys, "argv", command):
        runpy.run_module("moshi.server", run_name="__main__")


if __name__ == "__main__":
    main()
