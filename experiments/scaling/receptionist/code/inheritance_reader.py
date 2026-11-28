"""Resolve explicit overrides and permitted fallbacks before the speech query."""

import torch
from torch import nn
from torch.nn import functional as F

from .evidence import SpanPolicy, sentence_features
from .governing_reader import GoverningReader


class InheritanceHead(nn.Module):
    def __init__(self, inputs, width=96):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(2 * inputs), nn.Linear(2 * inputs, width)
        )
        self.position = nn.Embedding(512, width)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    4,
                    2 * width,
                    dropout=0,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(2)
            ]
        )
        self.norm = nn.LayerNorm(width)
        self.directive = nn.Linear(width, 1)
        self.permission = nn.Linear(width, 2)
        self.anchors = nn.Linear(width, 6)
        self.member_query = nn.Linear(width, width)
        self.member_key = nn.Linear(width, width)
        self.distance = nn.Embedding(33, 1)
        self.fields = nn.Linear(width, 3)
        self.null_pointer = nn.Linear(width, 3)
        self.general = nn.Linear(width, 15)
        self.general_null = nn.Linear(width, 15)
        for layer in (self.general, self.general_null, self.distance):
            nn.init.zeros_(layer.weight)
            if getattr(layer, "bias", None) is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, features, valid):
        pos = torch.arange(features.size(1), device=features.device)
        h = self.project(features) + self.position(pos) * 0.1
        for block in self.blocks:
            h = block(h, src_key_padding_mask=~valid)
        h = self.norm(h)

        def with_null(x):
            return F.pad(x.masked_fill(~valid[:, None, :], -1e4), (1, 0))

        directive = with_null(self.directive(h).transpose(1, 2)).squeeze(1)
        permission = self.permission(
            (directive.softmax(-1)[:, None, 1:] @ h).squeeze(1)
        )
        anchors = with_null(self.anchors(h).transpose(1, 2))
        weights = anchors.softmax(-1)[:, :, 1:]
        anchor = weights @ h
        proximity = self.distance(
            (pos[None, :] - pos[:, None]).clamp(-16, 16) + 16
        ).squeeze(-1)
        membership = (
            self.member_query(anchor)
            @ self.member_key(h).transpose(-1, -2)
            * h.size(-1) ** -0.5
        )
        membership = membership + weights @ proximity
        ptr = membership[:, :, None, :] + self.fields(h).transpose(1, 2)[:, None, :, :]
        ptr = torch.cat(
            (
                self.null_pointer(anchor).unsqueeze(-1),
                ptr.masked_fill(~valid[:, None, None, :], -1e4),
            ),
            -1,
        )
        mean = (h * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        residual = torch.cat(
            (self.general_null(mean).unsqueeze(1), self.general(h)), 1
        ).transpose(1, 2)
        return directive, permission, anchors, ptr, residual

    @staticmethod
    def resolve(parts, parent, *, disable_permission=False):
        directive, permission, anchors, ptr, residual = parts
        prob = ptr.softmax(-1)
        zero = torch.zeros_like(prob[:, :1])
        zero[:, :, :, 0] = 1
        exists = anchors.argmax(-1) != 0
        base = torch.where(exists[:, 0, None, None, None], prob[:, :1], zero)
        day = prob[:, 1:]
        inherit = permission.argmax(-1).bool() & (not disable_permission)
        fallback = (~exists[:, 1:, None]) | (
            inherit[:, None, None] & (day.argmax(-1) == 0)
        )
        resolved = torch.where(fallback[:, :, :, None], base, day).flatten(1, 2)
        return torch.where(
            (directive.argmax(-1) > 0)[:, None, None],
            resolved,
            (parent + residual).softmax(-1),
        )


class InheritanceReader(SpanPolicy):
    def __init__(self, inputs):
        super().__init__(inputs, applicability=True)
        self.requires_grad_(False)
        self.policy = InheritanceHead(inputs)
        self.disable_permission = False

    def context(self, x, g):
        keys, left, right, members = self.project_bank(x, g)
        valid = members.any(-1)
        features = sentence_features(x, members)
        allowed = valid & (self.superseded(features).squeeze(-1) < 0)
        b = len(x)
        day = torch.eye(5, device=x.device).repeat_interleave(3, 0).expand(b, -1, -1)
        field = torch.eye(3, device=x.device).repeat(5, 1).expand(b, -1, -1)
        q = self.sentence_query(torch.cat((day, field), -1))
        parent = (q @ keys.transpose(1, 2) * self.scale).masked_fill(
            ~F.pad(allowed, (1, 0), value=True)[:, None], -1e4
        )
        return features, valid, parent, left, right

    def publish(self, x, g):
        feat, v, parent, left, right = self.context(x, g)
        scores = self.policy.resolve(
            self.policy(feat, v), parent, disable_permission=self.disable_permission
        )
        return scores.transpose(1, 2), left, right, v, g

    forward = GoverningReader.forward
