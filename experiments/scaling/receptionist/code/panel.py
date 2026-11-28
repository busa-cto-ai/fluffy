"""Held-out intervention assignments for microphone recordings, independent of model outputs."""

import random

from src.context import Pack

from .corpus import DAYS, FIELDS, SERVICES, SIZES, inventory, questions
from .retrieval import catalogue

CONDITIONS = (
    "current",
    "revision",
    "empty",
    "irrelevant",
    "archived",
    "swap_descriptions",
)


def cases(split, limit=None):
    recordings = list(questions(split))
    # Stratify across acoustic slots; cycle days and fields instead of taking one easy prefix.
    rng = random.Random(f"receptionist-panel-v1/{split}")
    rng.shuffle(recordings)
    for i, row in enumerate(recordings if limit is None else recordings[:limit]):
        episode = i % SIZES[split]
        # Paired revisions need a supported field. Missing-field cases are separately retained.
        for condition in (*CONDITIONS, "missing_field"):
            base = (
                "current" if condition in ("revision", "missing_field") else condition
            )
            pack, gold = catalogue(split, episode, 1, condition=base)
            site, day, field = (row[k] for k in ("site", "day", "field"))
            source, answers = gold.get(site, (None, {}))
            evidence = answers.get((day, field))
            if condition in (
                "missing_field",
                "revision",
                "current",
                "swap_descriptions",
            ):
                offset = 0
                while (evidence is None) != (condition == "missing_field"):
                    offset += 1
                    if offset > SIZES[split]:
                        raise RuntimeError("Panel cannot satisfy condition")
                    pack, gold = catalogue(
                        split, (episode + offset) % SIZES[split], 1, condition=base
                    )
                    source, answers = gold[site]
                    evidence = answers.get((day, field))
            version = 1 if source else None
            if condition == "revision":
                doc = pack.docs[source]
                body = doc["sections"]["entry"]
                a, b = evidence["span"]
                values = [
                    v for v in inventory(split, FIELDS[field]) if v != evidence["value"]
                ]
                value = random.Random(row["id"]).choice(values)
                new_body = body[:a] + value + body[b:]
                assert len(new_body) == len(body) and new_body[a:b] != body[a:b]
                documents = [
                    dict(d, sections=dict(d["sections"])) for d in pack.docs.values()
                ]
                target = next(d for d in documents if d["id"] == source)
                target.update(version=2, sections={"entry": new_body})
                pack = Pack({"scope": pack.scope, "documents": documents})
                evidence = {**evidence, "value": value}
                version = 2
            yield (
                row,
                condition,
                pack,
                {"source": source, "version": version, "evidence": evidence},
            )


def weekday_cases(split):
    """Keep source, revision and field fixed across two phrasings and five spoken weekdays."""
    scripts = list(questions(split))
    used = set()
    for site, service in enumerate(SERVICES):
        for field, name in enumerate(FIELDS):
            episodes = list(range(SIZES[split]))
            random.Random(f"weekday-rules-v1/{split}/{service}/{name}").shuffle(
                episodes
            )
            for episode in episodes:
                if episode in used:
                    continue
                pack, gold = catalogue(split, episode, 1)
                source, answers = gold[site]
                evidence = [answers[d, field] for d in range(len(DAYS))]
                if not all(evidence):
                    continue
                defaults = {e["value"] for e in evidence if e["rule"] == "default"}
                exceptions = [e["value"] for e in evidence if e["rule"] == "exception"]
                # Each exception must require a different audible answer.
                if (
                    len(defaults) == 1
                    and len(exceptions) == 3
                    and len(set(exceptions) | defaults) == 4
                ):
                    break
            else:
                raise ValueError(
                    f"No distinct default and exceptions for {split}/{service}/{name}"
                )
            used.add(episode)
            for row in scripts:
                if (row["site"], row["field"]) != (site, field):
                    continue
                key = evidence[row["day"]]
                yield (
                    row,
                    key["rule"],
                    pack,
                    {
                        "source": source,
                        "version": 1,
                        "evidence": key,
                        "default_value": next(iter(defaults)),
                        "scope": pack.scope,
                        "family": row["family"],
                        "site": service,
                        "field": name,
                        "day": DAYS[row["day"]],
                    },
                )
