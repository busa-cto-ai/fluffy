"""Represent retired instructions and fields with no current supporting text."""

import torch
from torch import nn

from .scope_reader import ScopedReader, sentence_means, with_absence


class SupportedReader(ScopedReader):
    def __init__(self, inputs, kind):
        super().__init__(inputs, kind)
        self.requires_grad_(False)
        self.authority = nn.Linear(inputs, 4)
        self.check_fields = True
        self.check_excluded = True

    def publish(self, x, g):
        scores, left, right, valid, ordinary, first, end, groups = super().publish(x, g)
        means, mask = sentence_means(x, g)
        roles = self.authority(means).masked_fill(~mask[:, :, None], -1e4).amax(1)
        if self.check_excluded:
            active = with_absence(self.operator.scope, means, mask).argmax(-1) > 0
            strict = (~active) & (roles[:, 3] > 0)
            if strict.any():
                # Only out-of-scope policy text was found. Read any explicit exception,
                # withhold an omitted field, and leave other weekdays eligible for the ordinary rule.
                feat, v, old, _, _ = self.context(x, g)
                directive, perm, anchors, ptr, residual = self.policy(feat, v)
                directive = torch.zeros_like(directive)
                directive[:, 1] = 1
                perm = torch.zeros_like(perm)
                perm[:, 0] = 1
                resolved = self.policy.resolve(
                    (directive, perm, anchors, ptr, residual), old
                )
                scores = torch.where(
                    strict[:, None, None], resolved.transpose(1, 2), scores
                )
                ordinary = ordinary & ~strict
        if self.check_fields:
            supported = (roles[:, :3] > 0).repeat(1, 5)
            missing = torch.zeros_like(scores)
            missing[:, 0] = 1
            scores = torch.where(supported[:, None, :], scores, missing)
        return scores, left, right, valid, ordinary, first, end, groups
