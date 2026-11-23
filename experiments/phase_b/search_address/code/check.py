"""Check the proposed search/document address independently of model weights."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Table:
    generation: int
    rows: tuple[str, ...] | None = None


class History:
    """Single session and revision. A tuple snapshot pins immutable search results."""

    def __init__(self):
        self.tables = [None] * 8
        self.next_generation = 0

    def issue(self):
        generation = self.next_generation
        self.next_generation += 1
        self.tables[generation % 8] = Table(generation)
        return generation

    def publish(self, generation, rows):
        slot = generation % 8
        if self.tables[slot] != Table(generation):
            return False
        self.tables[slot] = Table(generation, tuple(rows[:32]))
        return True


def resolve(snapshot, address):
    if type(address) is not int or not 0 <= address < 256:
        raise ValueError("Address must fit in a byte")
    table = snapshot[address >> 5]
    slot = address & 31
    if table is None or table.rows is None or slot >= len(table.rows):
        raise ValueError("Address has no published candidate")
    return table.generation, table.rows[slot]


def check():
    history = History()
    for _ in range(4):
        first, second = history.issue(), history.issue()
        for gen in (second, first):
            assert history.publish(gen, [f"source-{gen}-{d}" for d in range(32)])
    pinned = tuple(history.tables)
    for s in range(8):
        for d in range(32):
            address = (s << 5) | d
            hot = [int(i == s) for i in range(8)] + [int(i == d) for i in range(32)]
            assert len(hot) == 40 and sum(hot) == 2
            assert (hot[:8].index(1), hot[8:].index(1)) == (address >> 5, address & 31)
            assert resolve(pinned, address) == (s, f"source-{s}-{d}")

    ninth = history.issue()
    assert ninth == 8 and not history.publish(0, ["obsolete"])
    for address in (0, 31):
        try:
            resolve(history.tables, address)
        except ValueError:
            pass
        else:
            raise AssertionError("Pending generation exposed old candidates")
    assert history.publish(ninth, ["replacement"])
    assert resolve(history.tables, 0) == (8, "replacement")
    assert resolve(pinned, 0) == (0, "source-0-0")
    assert resolve(history.tables, 255) == (7, "source-7-31")

    delayed = History()
    oldest = delayed.issue()
    for _ in range(8):
        assert delayed.publish(delayed.issue(), ["current"])
    assert not delayed.publish(oldest, ["late"])
    assert resolve(delayed.tables, 0) == (8, "current")
    return {
        "packed_and_one_hot_addresses_checked": 256,
        "out_of_order_searches_published": 8,
        "late_generation_rejected": True,
        "pinned_read_source_after_wrap": resolve(pinned, 0)[1],
        "new_read_source_after_wrap": resolve(history.tables, 0)[1],
        "optimizer_steps": 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = json.dumps(check(), indent=2) + "\n"
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "report.json").write_text(report)
    print(report, end="")
