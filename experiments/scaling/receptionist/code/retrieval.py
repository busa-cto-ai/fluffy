"""Speech-conditioned SEARCH and a metadata-only pointer to a versioned READ."""

import argparse
import hashlib
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from experiments.phase_b.b4_retrieval.code.policy import Policy, describe
from src.context import Ledger, Pack, Role, resolve
from src.evidence import PassageEncoder
from src.query import BOS, EOS

from .corpus import SERVICES, schedule, write_json

QUERIES = [s + " schedule" for s in SERVICES]
STATUS = {
    "train": (
        (
            "Current approved edition",
            "Active schedule for visitors",
            "Current schedule in effect",
        ),
        (
            "Archived previous edition",
            "Obsolete copy for reference",
            "Archived schedule superseded",
        ),
    ),
    "development": (
        ("Current approved copy for guests",),
        ("Archived previous copy for guests",),
    ),
    "test": (
        ("Current edition for appointments",),
        ("Archived edition for appointments",),
    ),
}


def catalogue(split, episode, revision, *, condition="current"):
    """Construct the caller's pack. Gold source IDs and span labels never enter the policy."""
    if condition not in (
        "current",
        "empty",
        "irrelevant",
        "archived",
        "swap_descriptions",
    ):
        raise ValueError(condition)
    raw = {"scope": f"{split}-handbook-{episode}", "documents": []}
    gold = {}
    for site, service in enumerate(SERVICES):
        for edition in range(2):
            if condition == "empty" or (condition == "archived" and edition == 0):
                continue
            source = hashlib.sha256(
                f"{split}/{episode}/{site}/{edition}".encode()
            ).hexdigest()[:16]
            body, keys = schedule(
                split,
                episode,
                revision + edition * 300,
                site,
                irrelevant=condition == "irrelevant",
            )
            active = edition == int(condition == "swap_descriptions")
            preview = random.Random(source).choice(STATUS[split][0 if active else 1])
            raw["documents"].append(
                {
                    "id": source,
                    "version": revision,
                    "title": f"{service.capitalize()} visitor schedule",
                    "preview": preview,
                    "sections": {"entry": body},
                }
            )
            if active:
                gold[site] = (source, keys)
    return Pack(raw), gold


def site_state(probs):
    return F.pad(probs, (0, 6 - probs.size(-1)))


def train(out):
    torch.set_num_threads(2)
    rng = random.Random(99)
    torch.manual_seed(99)
    encoder = PassageEncoder(64).eval()
    descriptions = []
    roles = []
    active = []
    for site, service in enumerate(SERVICES):
        for typ, forms in enumerate(STATUS["train"]):
            for text in forms:
                for title in (
                    service + " visitor schedule",
                    service + " handbook",
                    "Weekly " + service + " schedule",
                ):
                    descriptions.append((title, text))
                    roles.append(site)
                    active.append(typ == 0)
    encoded = describe(encoder, descriptions)
    policy = Policy(len(encoder.tokenizer))
    opt = torch.optim.AdamW(
        [
            {
                "params": [
                    p
                    for n, p in policy.named_parameters()
                    if n != "edition_tokens.weight"
                ]
            },
            {"params": policy.edition_tokens.parameters(), "lr": 0.03},
        ],
        lr=0.003,
    )
    for step in range(700):
        site = rng.randrange(3)
        state = site_state(
            0.85 * torch.eye(3)[site, None] + 0.15 * torch.rand(24, 3).softmax(-1)
        )
        ctx = policy.decoder.init(state)
        hidden = ctx
        last = torch.full((24,), BOS)
        loss = 0
        labels = [*QUERIES[site].encode(), EOS]
        for byte in labels:
            hidden = policy.decoder.cell(policy.decoder.tokens(last) + ctx, hidden)
            last = torch.full_like(last, byte)
            loss += F.cross_entropy(policy.decoder.out(hidden), last) / len(labels)
        rows = rng.sample(
            [i for i in range(len(roles)) if roles[i] != site or not active[i]], 4
        )
        target = len(rows)
        if rng.random() < 0.8:
            target = rng.randrange(5)
            rows.insert(
                target,
                rng.choice(
                    [i for i in range(len(roles)) if roles[i] == site and active[i]]
                ),
            )
        desc = encoded.take(rows)
        relevance, edition = policy.relevance(state, desc)
        loss += F.binary_cross_entropy_with_logits(
            relevance,
            torch.tensor([roles[i] == site for i in rows]).float().expand_as(relevance),
        )
        loss += F.binary_cross_entropy_with_logits(
            edition, torch.tensor([active[i] for i in rows]).float()
        )
        loss += F.cross_entropy(policy.scores(state, desc), torch.full((24,), target))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    out.mkdir(parents=True, exist_ok=False)
    torch.save(policy.state_dict(), out / "retrieval.pt")
    write_json(
        out / "fit.json",
        {
            "steps": 700,
            "seed": 99,
            "training_inputs": "topic probabilities, query spellings, candidate titles and edition descriptions only",
        },
    )


class Tools:
    def __init__(self, weights, *, directory=None):
        self.encoder = PassageEncoder(64, directory=directory).eval()
        self.policy = Policy(len(self.encoder.tokenizer)).eval()
        self.policy.load_state_dict(
            torch.load(weights, weights_only=True, map_location="cpu")
        )

    @torch.inference_mode()
    def lookup(self, pack, site, tick=0):
        ledger = Ledger(pack, SimpleNamespace(records=1), Role(1, "", ""))
        site = site_state(site.detach().cpu())
        search = ledger.issue(1, tick, ledger.scene)
        query, _ = self.policy.decoder(site, cap=32)
        hits = pack.search(query, 8, tick + 256)
        ledger.complete(search, {"query": query, "limit": 8}, hits, tick + 1)
        slot = ledger.scene.generation % 8
        rows = ledger.scene.tables[slot].rows
        trace = {"query": query, "candidates": [r.source for r in rows], "source": None}
        index = self.policy.choose(site, self.encoder, rows)
        if index is None:
            return None, trace
        address = 32 * slot + index
        request = ledger.issue(2, tick + 2, ledger.scene)
        bound = resolve(request.scene, address, "entry")
        passage = pack.read(bound, "entry", tick + 3, 4096)
        accepted = ledger.complete(
            request, {"address": address, "section": "entry"}, passage, tick + 3
        )
        if not accepted:
            return None, trace
        trace.update(
            source=bound.source, version=bound.version, address=address, section="entry"
        )
        return passage, trace


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    train(p.parse_args().out)
