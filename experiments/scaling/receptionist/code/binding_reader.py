"""Resolve explicit weekday field notices at READ publication from contextual text."""

import torch
from torch import nn
from torch.nn import functional as F

from .scope_reader import ScopedReader, sentence_means


class BindingHead(nn.Module):
    def __init__(self, inputs, *, token_authority=False):
        super().__init__()
        self.status = nn.Linear(
            inputs, 3
        )  # Other rule, current notice, withdrawn notice.
        self.field = nn.Linear(inputs, 3)
        self.token_query = nn.Linear(inputs, 1, bias=False) if token_authority else None
        if self.token_query is not None:
            nn.init.zeros_(self.token_query.weight)

    def pool_authority(self, x, member):
        """Pool contextual READ states independently within each sentence mask."""
        if self.token_query is None:
            weights = member.to(x.dtype) / member.sum(-1, keepdim=True).clamp_min(1)
        else:
            logits = self.token_query(x).transpose(1, 2)
            logits = logits.masked_fill(~member, torch.finfo(logits.dtype).min)
            weights = logits.softmax(-1).masked_fill(~member, 0)
        return weights @ x

    def route(self, means, valid, *, authority=None):
        status = self.status(means if authority is None else authority).argmax(-1)
        field = self.field(means).argmax(-1)
        # Other rule types (e.g. a weekday exception) use the parent's full policy.
        marked_book = valid.any(1) & ((status != 0) | ~valid).all(1)
        live = valid & (status == 1)
        candidates = F.one_hot(field, num_classes=3).bool() & live[:, :, None]
        # A field requires one unambiguous current statement. Column 0 in the bank is null.
        unique = candidates.sum(1) == 1
        span = candidates & unique[:, None, :]
        scores = torch.cat((~unique[:, None, :], span), 1).to(means.dtype)
        return marked_book, scores.repeat(1, 1, 5)


class BindingReader(ScopedReader):
    def __init__(self, inputs, kind, *, token_authority=False):
        super().__init__(inputs, kind)
        self.requires_grad_(False)
        self.binding = BindingHead(inputs, token_authority=token_authority)

    def publish(self, x, g):
        scores, left, right, valid, ordinary, start, end, groups = super().publish(x, g)
        means, present = sentence_means(x, g)
        authority = None
        if self.binding.token_query is not None:
            members = (
                g[:, None, :]
                == torch.arange(means.size(1), device=g.device)[None, :, None]
            )
            authority = self.binding.pool_authority(x, members)
        marked, resolved = self.binding.route(means, present, authority=authority)
        return (
            torch.where(marked[:, None, None], resolved, scores),
            left,
            right,
            valid,
            marked | ordinary,
            start,
            end,
            groups,
        )
