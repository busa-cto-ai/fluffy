"""Audio-query cross-attention over token K/V with a learned abstention key.

Training knows the supporting span in generated notes. Inference receives only
plain passage text and the user's acoustic state.
"""

import torch
from torch import nn

from src.context import Passage
from src.evidence import PassageEncoder
from src.text import pack

from .data import ANSWERS
from .reader import BytePassage, passage


class WordpiecePassage(PassageEncoder):
    def __init__(self, width, sentence=False, local=False, *, bert_dir=None):
        super().__init__(width, directory=bert_dir)
        self.sentence = sentence
        self.local = local
        self.kv = nn.Linear(768 if local else (512 if sentence else 256), 2 * width)

    def contextual_states(self, record, byte_limit, pinned):
        ids, types, body = self.inputs(record, byte_limit, pinned)
        contextual = self.bert(input_ids=ids, token_type_ids=types).last_hidden_state
        lexical = self.bert.get_input_embeddings()(ids)
        states = torch.cat(
            [
                nn.functional.layer_norm(contextual, (128,)),
                nn.functional.layer_norm(lexical, (128,)),
            ],
            -1,
        )[0, body]

        if not self.sentence:
            return states
        # Keep the full bidirectional token state. Add its sentence's mean
        # so a spoken query can distinguish two roles inside one excerpt.
        tokens = ids[0, body]
        stops = self.tokenizer.convert_tokens_to_ids([".", "?", "!"])
        boundaries = torch.isin(tokens, tokens.new_tensor(stops))
        groups = boundaries.long().cumsum(0) - boundaries.long()
        sums = states.new_zeros(len(states), states.size(-1)).index_add_(
            0, groups, states
        )
        counts = torch.bincount(groups, minlength=len(states)).clamp_min(1)
        means = (sums / counts[:, None])[groups]
        if not self.local:
            return torch.cat([states, means], -1)
        # Encode each sentence on its own as a second view. Its roles and
        # token positions then survive swapping the order of two sentences.
        local = []
        for group in groups.unique_consecutive():
            selected = tokens[groups == group][None]
            start = tokens.new_tensor([[self.tokenizer.cls_token_id]])
            end = tokens.new_tensor([[self.tokenizer.sep_token_id]])
            block = self.bert(
                input_ids=torch.cat([start, selected, end], dim=1)
            ).last_hidden_state[0, 1:-1]
            block = nn.functional.layer_norm(block, (128,))
            local.append(torch.cat([block, block.mean(0).expand_as(block)], -1))
        return torch.cat([states, means, torch.cat(local)], -1)


class SpanReader(nn.Module):
    def __init__(
        self, encoder, width=64, sentence=False, semantic=False, local=False, *, bert_dir=None
    ):
        super().__init__()
        self.encoder = (
            WordpiecePassage(width, sentence, local, bert_dir=bert_dir)
            if encoder == "bert"
            else BytePassage(width)
        )
        if encoder == "bert":
            self.encoder.bert.requires_grad_(False)
        self.intent_projection = nn.Linear(192, 6) if semantic else None
        self.q = (
            nn.Linear(6, width)
            if semantic
            else nn.Sequential(nn.LayerNorm(192), nn.Linear(192, width), nn.Tanh())
        )
        self.null = nn.Parameter(torch.zeros(1, 2 * width))
        self.values = nn.Linear(width, len(ANSWERS) - 1)

    def bank(self, texts, cache=None, lexical_only=False):
        if len(texts) > 2:
            raise ValueError("Supply at most two passages")
        entries = []
        for slot, text in enumerate(texts):
            record = text if isinstance(text, Passage) else passage(text, slot)
            key = (text, slot)
            if cache is None:
                h = self.encoder.contextual_states(record, 256, False)
            else:
                if key not in cache:
                    with torch.no_grad():
                        cache[key] = self.encoder.contextual_states(record, 256, False)
                h = cache[key]
            if lexical_only:
                context, lexical = h.chunk(2, -1)
                h = torch.cat([torch.zeros_like(context), lexical], -1)
            entries.append((record.identity, self.encoder.kv(h).chunk(2, -1)))
        entries.append((("no supporting token",), self.null.chunk(2, -1)))
        return pack(entries) if texts else None

    def read(self, x, bank):
        if self.intent_projection is None:
            q = self.q(x)
        else:
            # A soft distribution over learned acoustic intents reduces speaker
            # variation while retaining uncertainty in the attention query.
            q = self.q((self.intent_projection(x) / 0.5).softmax(-1))
        if bank is None:
            prob = x.new_zeros(len(x), len(ANSWERS))
            prob[:, 0] = 1
            return prob.clamp_min(1e-12).log(), x.new_zeros(len(x), 1)
        score = q @ bank.k.T / bank.k.size(1) ** 0.5
        attention = score.softmax(-1)
        facts = self.values(bank.v[:-1]).softmax(-1)
        probs = torch.cat([attention[:, -1:], attention[:, :-1] @ facts], dim=-1)
        return probs.clamp_min(1e-12).log(), score.log_softmax(-1)

    def forward(self, x, bank):
        return self.read(x, bank)[0]
