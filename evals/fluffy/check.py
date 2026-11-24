"""Run the 0.3 structural audit offline. Never call optimizer.step."""

import argparse
import hashlib
import json
import math
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from fluffy.checkpoint import restore_checkpoint, save_checkpoint
from fluffy.evidence import ENCODER_ID
from fluffy.fixtures import CODEC, ROOT
from fluffy.model import Config, Policy
from fluffy.train import session_backward
from fluffy.trajectory import compile_session, segment, terms

from .protocol import (
    addresses,
    context_interventions,
    cutoff_training,
    failures,
    query_grammar,
    rejects,
    stream_replay,
)
from .tensors import close, speech_reference, text_reference


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training_path():
    manifest = ROOT / "datasets/fluffy/fixture/index.json"
    index = json.loads(manifest.read_text())
    row = index["sessions"][0]
    shard = manifest.parent / row["file"]
    assert digest(shard) == row["sha256"] and index["codec"] == CODEC
    sample = torch.load(shard, weights_only=True)
    m = Policy(Config())
    batch = compile_session(sample, m.c)
    n = len(batch["active"])
    counts = [n, n, int(batch["active"].sum()), 3, 3, 3, 3]
    names = ["voice", "action", "codec", "query", "search", "document", "section"]
    with torch.no_grad():
        outputs, args, arg_logits, _ = segment(m, batch, 0, n)
        loss = terms(outputs, args, batch, 0, n)
        expected = sum(
            loss[key].item() / count for key, count in zip(names, counts, strict=True)
        )
        events = [i for i, a in enumerate(batch["actions"]) if a]
        # Independent negative log likelihood for each typed argument event.
        for i in events:
            a = batch["actions"][i]
            if a["op"] == "SEARCH":
                target = [*a["query"].encode(), 256]
                logits = arg_logits[i].log_softmax(-1)
                expected_query = -logits[torch.arange(len(target)), target].mean()
                close(args["query"].pop(0), expected_query, 1e-6)
            else:
                addr = a["address"]
                scene = batch["observations"][i].scene
                sec = (
                    scene.tables[addr >> 5].rows[addr & 31].sections.index(a["section"])
                )
                for name, logit, ref in zip(
                    names[-3:], arg_logits[i], (addr >> 5, addr & 31, sec), strict=True
                ):
                    close(args[name].pop(0), -logit.log_softmax(-1)[ref], 1e-6)
    before = {name: p.detach().clone() for name, p in m.named_parameters()}
    observed = session_backward(m, batch, 7)
    assert abs(observed - expected) < 1e-4
    gradients = [p.grad for p in m.parameters()]
    assert all(
        g is not None and torch.isfinite(g).all() and g.abs().max() > 0
        for g in gradients
    )
    for name, p in m.named_parameters():
        assert torch.equal(before[name], p)
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "last.pt"
        opt = torch.optim.AdamW(m.parameters())
        provenance = {
            "architecture": "fluffy-0.3",
            "evidence_encoder": ENCODER_ID,
            "config": asdict(m.c),
            "dataset_sha256": digest(manifest),
            "codec": CODEC,
        }
        save_checkpoint(checkpoint, m, opt, 0, provenance)
        restored = Policy(m.c)
        optimizer = torch.optim.AdamW(restored.parameters())
        assert restore_checkpoint(checkpoint, restored, optimizer, provenance) == 0
        rejects(
            lambda: restore_checkpoint(
                checkpoint, restored, optimizer, provenance | {"codec": "wrong"}
            )
        )
        with torch.no_grad():
            again = segment(restored, batch, 0, n)[0]
            for a, b in zip(outputs, again, strict=True):
                close(a, b)
    m.zero_grad(set_to_none=True)
    mixed = session_backward(m, batch, 9, True)
    assert math.isfinite(mixed) and all(
        torch.isfinite(p.grad).all() for p in m.parameters()
    )
    return {
        "optimizer_steps": 0,
        "parameter_tensors_with_nonzero_gradient": len(gradients),
        "objective_terms": names,
        "full_vs_chunked_loss_delta": abs(observed - expected),
        "cpu_bfloat16_backward_finite": True,
        "fixture_sha256": row["sha256"],
    }


@torch.inference_mode()
def full_preset():
    config = Config(**json.loads((ROOT / "experiments/fluffy/pilot.json").read_text()))
    m = Policy(config)
    n = config.window + 3
    user = torch.randint(config.vocab, (n, config.books))
    prev = user.roll(1, 0)
    prev[0] = config.vocab + 1
    status = torch.zeros(n, dtype=torch.long)
    pending = torch.zeros(n, 4)
    h, _ = m.core(user, prev, status, pending)
    cache = None
    parts = []
    for a, b in [(0, n - 4), (n - 4, n - 1), (n - 1, n)]:
        y, cache = m.core(user[a:b], prev[a:b], status[a:b], pending[a:b], a, cache)
        parts.append(y)
    error = (torch.cat(parts) - h).abs().max().item()
    close(torch.cat(parts), h, 1e-5)
    k, v = cache[1][-1]
    assert len(cache[1]) == config.layers and k.shape == v.shape == (
        config.kv_heads,
        config.window - 1,
        config.width // config.heads,
    )
    manifest = json.loads((ROOT / "datasets/fluffy/fixture/index.json").read_text())
    row = manifest["sessions"][0]
    batch = compile_session(
        torch.load(ROOT / "datasets/fluffy/fixture" / row["file"], weights_only=True),
        config,
    )
    out, loss, _, _ = segment(m, batch, 0, len(batch["user"]))
    assert out[1].shape == (len(batch["user"]), 8, 2048) and all(
        len(v) == 3 for v in loss.values()
    )
    return {
        "policy_parameters": sum(p.numel() for p in m.parameters()),
        "ticks": n,
        "max_chunk_error": error,
        "kv_cache_shape_per_layer": list(k.shape),
        "preset": asdict(config),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Write the JSON report to a new file")
    ap.add_argument(
        "--pilot",
        action="store_true",
        help="Also allocate and exercise the full 12-layer model",
    )
    args = ap.parse_args()
    torch.set_num_threads(2)
    report = {
        "architecture": "fluffy-0.3",
        "torch": str(torch.__version__),
        "device": "cpu",
        "seed": 71,
        "speech_initialization": "random",
        "evidence_encoder": ENCODER_ID,
    }
    checks = [
        speech_reference,
        text_reference,
        addresses,
        query_grammar,
        cutoff_training,
        failures,
        context_interventions,
        stream_replay,
        training_path,
    ]
    if args.pilot:
        checks.append(full_preset)
    for check in checks:
        torch.manual_seed(71)
        report[check.__name__] = check()
    data = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x") as file:
            file.write(data)
    print(data, end="")


if __name__ == "__main__":
    main()
