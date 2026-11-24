"""Time two B1 passes on one GPU, without modifying a trained checkpoint."""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from src.admission import Admission
from src.model import Config, Policy
from src.shards import Corpus
from src.train import session_backward, session_order
from src.trajectory import compile_session

from .crossed_panel import EXPERIMENT
from .evaluate import write


def profile(args):
    config = Config(**json.loads(args.config.read_text()))
    if args.layers is not None:
        config = replace(config, layers=args.layers)
    torch.manual_seed(41)
    torch.set_num_threads(2)
    corpus = Corpus([EXPERIMENT / "data/paired-v1/train/codec"])
    corpus.admit(Admission(), "train", "paired")
    model = Policy(config).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    order = session_order(range(len(corpus)), 41, 0)
    use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    passes = []
    for _ in range(2):
        ticks = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(len(corpus)):
            batch = compile_session(corpus[next(order)], config)
            ticks += len(batch["active"])
            optimizer.zero_grad(set_to_none=True)
            session_backward(model, batch, 64, use_bf16)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1, error_if_nonfinite=True
            )
            optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        passes.append(
            {
                "steps": len(corpus),
                "ticks": ticks,
                "seconds": elapsed,
                "audio_seconds_per_wall_second": ticks * 0.08 / elapsed,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
        )
    result = {
        "preset": args.config.name,
        "layers": config.layers,
        "width": config.width,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "bf16_autocast": use_bf16,
        "parameter_dtype": str(next(model.parameters()).dtype),
        "parameters": sum(p.numel() for p in model.parameters()),
        "parameters_with_adam_state": sum(p.numel() for p in optimizer.state),
        "data_sha256": corpus.fingerprints[0],
        "seed": 41,
        "chunk_ticks": 64,
        "optimizer": "AdamW",
        "checkpoint_io": False,
        "passes": passes,
    }
    write(args.out, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--layers", type=int, help="Override depth for this capacity measurement only"
    )
    parser.add_argument("--out", type=Path, required=True)
    profile(parser.parse_args())
