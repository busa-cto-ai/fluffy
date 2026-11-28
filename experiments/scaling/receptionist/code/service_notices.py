"""English service notices reserved for evaluation, with occurrence-level clock labels."""

import re

from .corpus import ROOT, SERVICES
from .governing_audio import replacement
from .listener_review import read
from .retrieval import catalogue

MANIFEST = ROOT.parents[2] / "datasets/receptionist-v1/service-notices.json"
CLOCK = re.compile(
    r"(?<![\w:])(?:(?P<h12>1[0-2]|0?[1-9])(?::(?P<m12>[0-5]\d))?[ \t]*(?P<period>am|pm)"
    r"|(?P<h24>[01]\d|2[0-3]):(?P<m24>[0-5]\d)|(?P<noon>midday|noon))(?!\w)",
    re.IGNORECASE,
)


def canonical(match):
    if match["noon"]:
        return "12:00"
    if match["period"]:
        hour = int(match["h12"]) % 12 + 12 * (match["period"].lower() == "pm")
        return f"{hour:02d}:{match['m12'] or '00'}"
    return match.group()


def render_view(body, view):
    """Normalize every clock or preserve every literal. Both views retain source order."""
    if view not in ("raw", "canonical"):
        raise ValueError(view)
    chunks, clocks = [], []
    previous = length = 0
    for match in CLOCK.finditer(body):
        prefix = body[previous : match.start()]
        value = canonical(match) if view == "canonical" else match.group()
        start = length + len(prefix)
        length = start + len(value)
        chunks.extend((prefix, value))
        clocks.append((canonical(match), {"span": [start, length], "value": value}))
        previous = match.end()
    return "".join(chunks) + body[previous:], clocks


def panel():
    manifest = read(MANIFEST)
    if (manifest["split"], manifest["language"]) != ("external-development", "en"):
        raise ValueError("Expected external English evidence")
    for i, doc in enumerate(manifest["sources"]):
        site = SERVICES.index(doc["site"])
        base, refs = catalogue("development", 1900000 + i, 1)
        source = refs[site][0]
        for version, view in enumerate(("raw", "canonical"), 201):
            body, clocks = render_view(doc["body"], view)
            if [v for v, _ in clocks] != doc["clocks"]:
                raise ValueError(f"Clock sequence changed in {doc['id']}")
            pack = replacement(base, {"source": source}, body, version)
            for day, opening, closing in doc["queries"]:
                for field, index in enumerate((opening, closing)):
                    value, gold = (None, None) if index is None else clocks[index]
                    yield (
                        {
                            "document": doc["id"],
                            "site": site,
                            "day": day,
                            "field": field,
                            "scope": "closed"
                            if day in doc["closed_days"]
                            else "unstated"
                            if gold is None
                            else "supported",
                            "source": source,
                            "version": version,
                            "view": view,
                            "value": value,
                            "span": gold,
                            "body": body,
                            "title": pack.docs[source]["title"],
                        },
                        pack,
                    )
