"""Owned query decoder and description pointer for the bounded visitor handbook."""

import json
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from src.context import bounded
from src.query import QueryHead

ROOT = Path(__file__).resolve().parents[1]
AUDIO = Path("runs/b3-audio-01")
WEIGHTS = Path("runs/b4-retrieval-05/policy.pt")


class Descriptions(NamedTuple):
    titles: torch.Tensor
    previews: torch.Tensor
    preview_ids: torch.Tensor

    def take(self, indices):
        return Descriptions(*(field[indices] for field in self))


def describe(encoder, descriptions):
    """Only titles and previews enter the pointer. No source ID, slot or body."""
    pairs = [(bounded(t, 64), bounded(p or "", 128)) for t, p in descriptions]
    titles, previews = zip(*pairs, strict=True)
    tokens = encoder.tokenizer([*titles, *previews], padding=True, return_tensors="pt")
    with torch.no_grad():
        hidden = encoder.bert(**tokens).last_hidden_state
        lexical = encoder.bert.get_input_embeddings()(tokens.input_ids)
        mask = tokens.attention_mask.bool().unsqueeze(-1)
        features = []
        for state in (hidden, lexical):
            normalized = nn.functional.layer_norm(state, (state.size(-1),))
            features.append((normalized * mask).sum(1) / mask.sum(1).clamp_min(1))
        title, preview = torch.cat(features, -1).chunk(2, dim=0)
        ids = tokens.input_ids[len(pairs) :].clone()
        for special in encoder.tokenizer.all_special_ids:
            ids.masked_fill_(ids == special, 0)
        return Descriptions(title, preview, ids)


class Policy(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.decoder = QueryHead(6, 48, condition_each_step=True)
        self.audio = nn.Linear(6, 48)
        self.key = nn.Sequential(nn.Linear(256, 96), nn.GELU(), nn.Linear(96, 48))
        self.status = nn.Sequential(nn.Linear(256, 48), nn.GELU(), nn.Linear(48, 1))

        # A lexical residual learns edition markers from paired English descriptions.
        self.edition_tokens = nn.Embedding(vocab_size, 1, padding_idx=0)
        nn.init.zeros_(self.edition_tokens.weight)

    def relevance(self, state, descriptions):
        title, preview, ids = descriptions
        topic = self.audio(state) @ self.key(title).T / 48**0.5
        current = (
            self.edition_tokens(ids).sum(1).flatten()
            + self.status(preview).flatten().tanh()
        )
        return topic, current

    def scores(self, state, descriptions):
        topic, current = self.relevance(state, descriptions)
        # A READ needs both topical relevance and a usable edition. Null scores zero.
        eligible = torch.minimum(topic, current.unsqueeze(0))
        return torch.cat((eligible, torch.zeros_like(eligible[:, :1])), dim=-1)

    def choose(self, state, encoder, rows):
        if not rows:
            return None
        desc = describe(encoder, [(row.title, row.preview) for row in rows])
        slot = int(self.scores(state, desc).argmax())
        return None if slot == len(rows) else slot


def load_catalog():
    return json.loads((ROOT / "data/catalog.json").read_text())
