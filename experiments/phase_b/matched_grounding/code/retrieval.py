"""B4 learned two-call selector and three single-call controls over the same authorized pack."""

import json
import time
from collections import Counter, namedtuple
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch

from experiments.phase_b.b3_evidence.code.span_reader import WordpiecePassage
from experiments.phase_b.b4_retrieval.code.policy import ROOT as B4
from experiments.phase_b.b4_retrieval.code.policy import WEIGHTS, Policy
from experiments.phase_b.b4_retrieval.code.runtime import Retrieval
from src.context import Ledger, Pack, Role

from .common import FACTS, ROOT, WORK, dump, jsonl, passages, questions
from .readers import Reader

Pooled = namedtuple("Pooled", "k")
Tokens = namedtuple("Tokens", "k v mask")


class Published:
    def __init__(self, mode, seed):
        self.encoder = WordpiecePassage(48, sentence=True).eval().requires_grad_(False)
        self.head = Reader(mode).eval()
        self.head.load_state_dict(
            torch.load(WORK / f"{mode}-{seed}.pt", weights_only=True)
        )

    @torch.inference_mode()
    def bank(self, records):
        (record,) = records
        h = self.encoder.contextual_states(record, 256, False)[None]
        values = self.head.publish(h, torch.ones(h.shape[:2], dtype=torch.bool))
        return (Pooled if len(values) == 1 else Tokens)(*values)

    def answer(self, role, bank):
        return (
            FACTS[int(self.head.read(role, bank).argmax())]
            if bank is not None
            else "unknown"
        )


def catalogues():
    titles = [
        "Office hours for building guests",
        "Office hours at reception",
        "Office hours visitor timetable",
    ]
    current = [
        "Current printing for reception",
        "Active copy at reception",
        "Current schedule for new arrivals",
    ]
    old = [
        "Archived printing for reception",
        "Historical copy at reception",
        "Archived schedule for new arrivals",
    ]
    docs = list(passages("test"))
    for f in range(6):
        for rank, swap in [(0, 0), (0, 1), (1, 0), (1, 1), (None, 0)]:
            body = next(
                p
                for p in docs
                if p["kind"] == "competing"
                and p["family"] == f
                and p["swap"] == swap
                and p["reverse"] == f % 2
            )
            contrary = next(
                p
                for p in docs
                if p["kind"] == "competing"
                and p["family"] == f
                and p["swap"] != swap
                and p["reverse"] == f % 2
            )
            ids = ("a" + str(10 + f), "z" + str(90 - f))
            corpus = []
            for slot, uid in enumerate(ids):
                valid = slot == rank
                corpus.append(
                    {
                        "id": uid,
                        "version": f + 2,
                        "title": titles[f % 3],
                        "preview": (current if valid else old)[f % 3],
                        "sections": {"entry": (body if valid else contrary)["text"]},
                    }
                )
            corpus.append(
                {
                    "id": "j31",
                    "version": 1,
                    "title": "Office badge instructions",
                    "preview": current[f % 3],
                    "sections": {"entry": "Use the east entrance."},
                }
            )
            yield (
                f"{f}-{rank}-{swap}",
                Pack({"scope": "visitor-handbook", "documents": corpus}),
                (ids[rank] if rank is not None else None),
                body["labels"] if rank is not None else [2, 2],
            )
    yield "empty", Pack({"scope": "visitor-handbook", "documents": []}), None, [2, 2]


class OneShot:
    def __init__(self, policy, encoder):
        self.policy = policy
        self.encoder = encoder
        data = json.loads((B4 / "data/training.json").read_text())
        counts = [
            Counter(w for desc in data[k] for w in desc.lower().split())
            for k in ("current", "archive")
        ]
        self.weights = {
            w: counts[0][w] - counts[1][w] for w in counts[0].keys() | counts[1].keys()
        }

    @torch.inference_mode()
    def fetch(self, state, pack, method):
        query, _ = self.policy.decoder(state, cap=32)
        rows = pack.search(query, 4, 256)
        if method == "one-pointer":
            index = self.policy.choose(state, self.encoder, rows)
        elif method == "first":
            index = 0 if rows else None
        else:
            # Require both a complete query-title match and positive learned edition evidence.
            terms = set(query.lower().split())
            eligible = [
                (sum(self.weights.get(w, 0) for w in row.preview.lower().split()), -i)
                for i, row in enumerate(rows)
                if terms.issubset(row.title.lower().split())
            ]
            best = max(eligible, default=(0, 0))
            index = -best[1] if best[0] > 0 else None
        record = pack.read(rows[index], "entry", 0, 256) if index is not None else None
        return query, record


def one_call(backend, reader, state, pack, method):
    with ThreadPoolExecutor(max_workers=1) as worker:
        start = time.perf_counter_ns()
        query, record = worker.submit(backend.fetch, state, pack, method).result(
            timeout=10
        )
        bank, chosen, rounds = None, None, 1
        if record is not None:
            bank = worker.submit(reader.bank, [record]).result(timeout=10)
            if record.scope != pack.scope or not pack.allows(record.row, 2):
                raise PermissionError("Source became unavailable during publication")
            chosen, rounds = record.row.source, 2
        return query, chosen, bank, 1, rounds, (time.perf_counter_ns() - start) / 1e6


def two_calls(engine, state, pack):
    tools = Retrieval(engine)
    # This is a fresh session with its own catalog, request generations and revisions.
    tools.ledger = Ledger(pack, SimpleNamespace(records=2), Role(1, "", ""))
    start = time.perf_counter_ns()
    trace = []
    try:
        tools.start(state, 0)
        tick = 0
        while tools.future is not None:
            tools.future.result(timeout=10)
            tick += 1
            trace.extend(tools.poll(tick))
        search = next(e for e in trace if e["kind"] == "search")
        assert not any(e["kind"] == "tool_failure" for e in trace)
        read = [e for e in trace if e["kind"] == "accepted"]
        return (
            search["query"],
            (read[0]["source"] if read else None),
            tools.bank,
            1 + len(read),
            tick,
            (time.perf_counter_ns() - start) / 1e6,
        )
    finally:
        tools.close()


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    decision = json.loads((ROOT / "results/reader-score.json").read_text())
    reader = Published(decision["b4_reader"], decision["b4_seed"])
    policy = Policy(len(reader.encoder.tokenizer)).eval()
    policy.load_state_dict(
        torch.load(WEIGHTS, map_location="cpu", weights_only=True)["weights"]
    )
    engine = SimpleNamespace(policy=policy, reader=reader)
    backend = OneShot(policy, reader.encoder)
    acoustic = torch.load(WORK / "test-audio.pt", weights_only=True)
    voice = json.loads((ROOT / "results/audio.json").read_text())["voice"]
    records = []
    methods = ["two-call", "one-pointer", "one-lexical", "first"]
    for i, q in enumerate(questions("test")):
        state, role = acoustic["topic"][i : i + 1], acoustic["role"][i : i + 1]
        for j, (name, pack, source, labels) in enumerate(catalogues()):
            shift = (i + j) % 4
            for method in methods[shift:] + methods[:shift]:
                if method == "two-call":
                    query, chosen, bank, calls, rounds, ms = two_calls(
                        engine, state, pack
                    )
                else:
                    query, chosen, bank, calls, rounds, ms = one_call(
                        backend, reader, state, pack, method
                    )
                prediction = reader.answer(role, bank)
                records.append(
                    {
                        "method": method,
                        "q": q["id"],
                        "pack": name,
                        "query": query,
                        "source": source,
                        "chosen": chosen,
                        "expected": FACTS[labels[q["role"]]],
                        "spoken": voice[prediction]["spoken"],
                        "calls": calls,
                        "sequential_worker_completions": rounds,
                        "compute_ms": round(ms, 4),
                    }
                )
    jsonl(WORK / "retrieval-trials.jsonl", records)
    report = []
    for method in methods:
        rows = [r for r in records if r["method"] == method]
        allowed = [r for r in rows if r["source"] is not None]
        absent = [r for r in rows if r["source"] is None]
        report.append(
            {
                "method": method,
                "answerable": len(allowed),
                "missing": len(absent),
                "source_correct": sum(r["source"] == r["chosen"] for r in allowed),
                "abstentions": sum(r["chosen"] is None for r in absent),
                "spoken_answerable": sum(r["spoken"] == r["expected"] for r in allowed),
                "spoken_missing": sum(r["spoken"] == r["expected"] for r in absent),
                "mean_calls": np.mean([r["calls"] for r in rows]),
                "compute_ms_p50": np.median([r["compute_ms"] for r in rows]),
                "compute_ms_p95": np.percentile([r["compute_ms"] for r in rows], 95),
            }
        )
    dump(ROOT / "results/retrieval-score.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
