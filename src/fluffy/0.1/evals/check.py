"""Architecture acceptance checks with untrained weights and no optimizer steps."""

import argparse
import copy
import json
import time
from itertools import islice
from pathlib import Path
from threading import Event

import torch
from fluffy.model import Config, Policy
from fluffy.retrieval import PACK, lookup
from fluffy.runs import new_run_path
from fluffy.stream import Stream
from fluffy.train import ROOT, chunks, digest, losses, session_order
from fluffy.trajectory import View, compile_session, forward_session


def require(condition, description):
    if not condition:
        raise AssertionError(description)
    return True


def asynchronous(model, user):
    entered, release = Event(), Event()

    def blocked(pack, request):
        entered.set()
        if not release.wait(10):
            raise TimeoutError("Acceptance harness release timed out")
        return lookup(pack, request)

    stream = Stream(model, json.loads(PACK.read_text()), execute=blocked)
    try:
        _, _, state = stream.step(user, dispatch=False)
        assert stream.launch(state, 1) and entered.wait(3)
        for _ in range(7):
            stream.step(user, dispatch=False)
        stream.step(user, revision=1, dispatch=False)
        before = stream.tick
        assert not stream.view.records and not release.is_set()
        release.set()

        def drain():
            deadline = time.monotonic() + 5
            while stream.jobs:
                if time.monotonic() > deadline:
                    raise TimeoutError("Worker did not complete")
                stream.step(user, dispatch=False)
                time.sleep(0.001)

        drain()
        assert any(e["kind"] == "stale" for e in stream.events)
        assert not stream.view.records and not stream.view.hits
        _, _, state = stream.step(user, dispatch=False)
        assert stream.launch(state, 1)
        drain()
        assert len(stream.view.hits) == 1
        _, _, state = stream.step(user, dispatch=False)
        assert stream.launch(state, 2)
        drain()
        assert len(stream.view.records) == 1 and len(stream.encoded) == 1
        return {"ticks_while_worker_held": before - 1, "events": list(stream.events)}
    finally:
        release.set()
        stream.close()


def check(out):
    torch.manual_seed(71)
    torch.set_num_threads(1)
    c = Config(source_keys=True)
    model = Policy(c).eval()
    root = ROOT / "datasets/fixture"
    index = json.loads((root / "index.json").read_text())
    samples = {}
    for row in index["sessions"]:
        path = root / row["file"]
        assert digest(path) == row["sha256"]
        samples[row["session_id"]] = torch.load(path, weights_only=True)
    batch = compile_session(samples["original"], c)
    checks = {}
    with torch.no_grad():
        ref = forward_session(model, batch)
        swap = compile_session(samples["swap"], c)
        # Fix audio history and within-frame teacher tokens for this single-variable test.
        for k in ("user", "previous", "assistant"):
            swap[k] = batch[k]
        changed = forward_session(model, swap)
        publish = next(a for a, _, r in batch["spans"] if r)
        checks["same_logits_before_publication"] = require(
            all(torch.equal(x[:publish], y[:publish]) for x, y in zip(ref, changed)),
            "future evidence leak",
        )
        checks["speech_changes_at_publication"] = require(
            not torch.allclose(ref[1][publish], changed[1][publish]),
            "evidence disconnected",
        )
        checks["actions_independent_of_evidence_content"] = require(
            torch.equal(ref[2], changed[2]) and torch.equal(ref[3], changed[3]),
            "evidence crossed into action branch",
        )
        delayed = copy.deepcopy(samples["original"])
        record = next(e for e in delayed["events"] if e["kind"] == "evidence")
        record["tick"] += 6
        later = compile_session(delayed, c)
        no_fact = compile_session(samples["withheld"], c)
        checks["delay_withhold_stale"] = require(
            next(a for a, _, r in later["spans"] if r) == publish + 6
            and not any(r for _, _, r in no_fact["spans"])
            and all(
                r.source == "shipment_A184"
                for _, _, rs in compile_session(samples["repair"], c)["spans"]
                for r in rs
            ),
            "late evidence became visible",
        )
        v = View(1)
        for event in samples["original"]["events"]:
            v.apply(event, event["tick"])
        checks["expiry"] = require(bool(v.at(publish)[2]) and not v.at(93)[2], "expiry")
        state, _ = model.core(
            *(batch[k] for k in ("user", "previous", "status", "handles"))
        )
        checks["empty_and_closed_pass_through"] = require(
            model.read(state, []) is state
            and model.read(state, [model.encode_record("x", "shipment_A148")], False)
            is state,
            "nonidentity bypass",
        )

        def source_swap(policy):
            def read(a, b):
                records = [
                    policy.encode_record(a, "shipment_A148"),
                    policy.encode_record(b, "shipment_A184"),
                ]
                result = policy.read(state, records)
                torch.testing.assert_close(result, policy.read(state, records[::-1]))
                return result

            return (read("09:15", "14:30") - read("14:30", "09:15")).abs().max().item()

        text_only = Policy(Config()).eval()
        text_only.load_state_dict(model.state_dict())
        control_delta = source_swap(text_only)
        tagged_delta = source_swap(model)
        checks["two_records_keep_source_fact_association"] = require(
            control_delta < 1e-6 and tagged_delta > 1e-5, "source binding"
        )
        for chunk in (1, 13):
            cache = None
            parts = []
            for offset, part in chunks(batch, chunk, "cpu"):
                predicted, cache = forward_session(model, part, offset, cache, True)
                assert all(k.size(1) <= c.window - 1 for k, _ in cache)
                parts.append(predicted)
            for i, x in enumerate(ref):
                torch.testing.assert_close(
                    x, torch.cat([p[i] for p in parts]), atol=2e-5, rtol=2e-5
                )
            checks[f"chunk_{chunk}_matches_full_after_cache_rollover"] = True
        t = 27
        future = copy.deepcopy(samples["original"])
        future["assistant"][t:] = (future["assistant"][t:] + 1) % c.vocab
        future["user"][t + 1 :] = (future["user"][t + 1 :] + 1) % c.vocab
        variant = forward_session(model, compile_session(future, c))
        checks["no_future_audio_or_current_primary_target_leak"] = require(
            torch.equal(ref[1][:t], variant[1][:t])
            and torch.equal(ref[1][t, 0], variant[1][t, 0])
            and torch.equal(ref[2][: t + 1], variant[2][: t + 1]),
            "shifted input leak",
        )
        for depth in range(c.books):
            tokens = batch["assistant"][t : t + 1].clone()
            tokens[:, depth:] = (tokens[:, depth:] + 1) % c.vocab
            original = model.speech(state[t : t + 1], batch["assistant"][t : t + 1])[1]
            alternative = model.speech(state[t : t + 1], tokens)[1]
            assert torch.equal(original[:, : depth + 1], alternative[:, : depth + 1])
        checks["teacher_forced_depth_is_causal"] = True
        bad = copy.deepcopy(samples["original"])
        bad["events"][0]["tick"] = bad["actions"][0]["tick"]
        try:
            compile_session(bad, c)
        except ValueError as exc:
            checks["same_tick_action_status_rejected"] = require(
                "follow its labeled decision" in str(exc), "unexpected rejection"
            )
        else:
            raise AssertionError("Own action leaked into status")
        repair = compile_session(samples["repair"], c)
        assert [(a, [r.source for r in rs]) for a, _, rs in repair["spans"] if rs] == [
            (47, ["shipment_A184"])
        ]
        worker = asynchronous(model, batch["user"][0])
    # Exercise the trainer's four loss terms without taking an optimizer step.
    terms = losses(forward_session(model, batch), batch)
    sum(terms.values()).backward()
    checks["finite_gradients"] = require(
        all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()),
        "disconnected or nonfinite gradient",
    )
    config = Config(**json.loads((ROOT / "experiments/pilot.json").read_text()))
    with torch.device("meta"):
        pilot = Policy(config)
    report = {
        "checks": checks,
        "source_swap_max_hidden_delta": {
            "text_only": control_delta,
            "source_keys": tagged_delta,
        },
        "async_worker": worker,
        "fixture_ticks": {k: len(v["user"]) for k, v in samples.items()},
        "pilot_trainable_parameters": sum(p.numel() for p in pilot.parameters()),
        "torch": str(torch.__version__),
        "cpu_check_parameters": sum(p.numel() for p in model.parameters()),
        "optimizer_steps": 0,
    }
    names = list(samples)
    order = list(islice(session_order(names, 41, 0), 2 * len(names)))
    checks["sampler_covers_each_pass_and_resumes"] = require(
        sorted(order[: len(names)]) == sorted(names)
        and sorted(order[len(names) :]) == sorted(names)
        and list(islice(session_order(names, 41, 3), len(order) - 3)) == order[3:],
        "sample coverage or resume order",
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=new_run_path(__file__))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    check(args.out)
