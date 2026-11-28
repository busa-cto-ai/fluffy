import unittest

import torch

from .evidence import SpanPolicy
from .fact_ranker import FactRanker
from .proposal_data import panel_books
from .proposal_verifier import ProposalVerifier, proposal
from .reader_ceilings import token_span


class ProposalTest(unittest.TestCase):
    def test_verifier_can_only_change_acceptance(self):
        torch.manual_seed(612)
        parent = FactRanker(12).eval()
        groups = torch.tensor([[0, 0, 0, 1, 1, 2, 2], [0, 0, 0, -1, -1, -1, -1]])
        x = torch.randn(2, 7, 12)
        day = torch.eye(5)[None, :3].expand(2, -1, -1)
        field = torch.eye(3)[None].expand(2, -1, -1)
        state = parent.publish(x, groups)
        base, left, right = parent(state, day, field)
        features, winner, lo, hi = proposal(state, base, left, right)
        self.assertTrue(features.isfinite().all())
        offsets = list(zip(range(7), range(1, 8)))
        for b in range(2):
            for q in range(3):
                group = int(base[b, q, 1:].argmax())
                self.assertEqual(int(winner[b, q]), group)
                self.assertEqual(
                    [int(lo[b, q]), int(hi[b, q]) + 1],
                    token_span(group, left[b, q], right[b, q], groups[b], offsets),
                )
        for kind in ("span", "confidence"):
            adapted = ProposalVerifier(12, kind).eval()
            adapted.load_state_dict(parent.state_dict(), strict=False)
            bundle = {
                "inputs": 12,
                "proposal_verifier": kind,
                "fact_ranker": True,
                "weights": adapted.state_dict(),
                "acceptance_threshold": 0,
            }
            model = SpanPolicy.from_bundle(bundle).eval()
            masked, starts, ends = model(state, day, field)
            self.assertTrue(torch.equal(masked.argmax(-1), base.argmax(-1)))
            torch.testing.assert_close(starts, left)
            torch.testing.assert_close(ends, right)
            for t, expected in [(1e3, True), (-1e3, False)]:
                model.threshold = t
                scores = model(state, day, field)[0]
                self.assertTrue(((scores.argmax(-1) == 0) == expected).all())
                torch.testing.assert_close(scores[:, :, 1:], base[:, :, 1:])
            self.assertTrue(
                all(
                    n.startswith("verifier.")
                    for n, p in model.named_parameters()
                    if p.requires_grad
                )
            )

    def test_changes_and_deletions_with_matched_callers(self):
        books = list(panel_books())
        self.assertEqual(len(books), 24)
        scripts = set()
        for (_, _, day, field, variants), pair in books:
            intact, revised, missing, control = [k[day, field] for _, k in variants]
            self.assertNotEqual(intact["value"], revised["value"])
            self.assertIsNone(missing)
            self.assertEqual(intact["value"], control["value"])
            self.assertEqual(pair[0]["text"], pair[1]["text"])
            self.assertNotEqual(pair[0]["speaker"], pair[1]["speaker"])
            self.assertNotIn(pair[0]["text"], scripts)
            scripts.add(pair[0]["text"])
            for text, keys in variants:
                for key in keys.values():
                    if key:
                        self.assertEqual(text[slice(*key["span"])], key["value"])
