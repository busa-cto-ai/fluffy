"""Cross English proposal and outcome wording while keeping the printed facts fixed."""

from functools import cache
from itertools import product

from .clock_roles_data import editions
from .clock_roles_pooling import boundaries
from .corpus import ROOT, SERVICES
from .listener_review import read

DESIGN = ROOT / "data/decision-recombination.json"


@cache
def protocol():
    return read(DESIGN)


def recombinations(book, target, action_family, outcome_family, order):
    config = protocol()
    base = next(editions("development", book, "fresh"))
    printed = base["body"]
    regions = list(boundaries(printed))
    for restore, approve in product(range(2), repeat=2):
        notice = config["orders"][order].format(
            action=config["actions"][action_family][restore],
            outcome=config["outcomes"][outcome_family][approve],
        )
        chunks, start = [], 0
        for f, region in zip(base["order"], regions, strict=True):
            a, b = region["notice"]
            chunks.extend(
                (
                    printed[start:a],
                    notice if f == target else "This listing is in force",
                )
            )
            start = b
        body = "".join(chunks) + printed[start:]
        live = [True] * 3
        live[target] = restore == approve
        gold = []
        for f, s in enumerate(base["full"]):
            v = s["value"]
            if body.count(v) != 1:
                raise ValueError("Ambiguous printed value")
            a = body.index(v)
            gold.append({"value": v, "span": [a, a + len(v)]} if live[f] else None)
        yield {
            "panel": "recombined",
            "book": book,
            "body": body,
            "order": base["order"],
            "target": target,
            "current": live,
            "gold": gold,
            "factors": (restore, approve),
            "wording": (action_family, outcome_family, order),
        }


def written_cases():
    cfg = protocol()
    cells = product(
        range(len(cfg["actions"])),
        range(len(cfg["outcomes"])),
        range(len(cfg["orders"])),
        range(3),
    )
    for i, (action, outcome, order, field) in enumerate(cells):
        for row in recombinations(
            cfg["written_start"] + 2 * i, field, action, outcome, order
        ):
            yield row | {
                "day": i % 5,
                "title": SERVICES[i % 3].capitalize() + " visitor schedule",
            }
