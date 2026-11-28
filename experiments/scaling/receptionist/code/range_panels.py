"""Source-disjoint service hours, single-occurrence revisions and unsupported-time probes."""

from .corpus import SERVICES
from .governing_audio import replacement
from .listener_review import read
from .range_fit import CONFIRM
from .range_reader import CLOCK, clock_value
from .retrieval import catalogue
from .service_notice_calls import trials as development

STRESS = (
    (
        "closure-window",
        "The library will be closed on Friday from 8am to 5pm for staff training.",
        4,
        None,
        None,
    ),
    (
        "wrong-service",
        "Deliveries are accepted at the library on Tuesday from 9am to 4pm. Visitor hours have not been announced.",
        1,
        None,
        None,
    ),
    ("split-day", "Monday: 8am to noon and 2pm to 6pm", 0, 0, 3),
    (
        "break",
        "Thursday visitor hours are 9am to 6pm, with a break from noon to 1pm.",
        3,
        0,
        1,
    ),
    (
        "exception",
        "Weekdays: 8am to 4pm. On Wednesday only the library opens at 10am and closes at 5pm.",
        2,
        2,
        3,
    ),
    (
        "expired",
        "Friday's hours of 9am to 5pm were withdrawn. The replacement hours are pending.",
        4,
        None,
        None,
    ),
)


def source_rows(doc, idx, view, body, queries, version):
    site = SERVICES.index(doc["site"])
    base, refs = catalogue("development", 2300000 + idx, 1)
    source = refs[site][0]
    pack = replacement(base, {"source": source}, body, version)
    clocks = [
        {"span": list(m.span()), "value": m.group()} for m in CLOCK.finditer(body)
    ]
    for d, o, c in queries:
        for f, j in enumerate((o, c)):
            gold = clocks[j] if j is not None else None
            yield (
                {
                    "document": doc["id"],
                    "view": view,
                    "site": site,
                    "day": d,
                    "field": f,
                    "body": body,
                    "title": pack.docs[source]["title"],
                    "source": source,
                    "version": version,
                    "span": gold,
                    "value": clock_value(gold["value"]) if gold else None,
                    "scope": "supported" if gold else "unsupported",
                },
                pack,
            )


def panels():
    for r, pack in development():
        yield r | {"view": "development-" + r["view"]}, pack
    docs = read(CONFIRM)["sources"]
    for i, doc in enumerate(docs):
        body = doc["body"]
        matches = list(CLOCK.finditer(body))
        values = [clock_value(m.group()) for m in matches]
        if values != doc["clocks"]:
            raise ValueError("Clock sequence in published source changed")
        yield from source_rows(doc, i, "confirmation", body, doc["queries"], 301)
        # Reassign one occurrence, preserving every other character and the directory.
        q = next(q for q in doc["queries"] if q[1] is not None)
        slot = q[1 + i % 2]
        old = matches[slot]
        revised = "11:15" if values[slot] != "11:15" else "13:45"
        body = body[: old.start()] + revised + body[old.end() :]
        yield from source_rows(doc, i, "revised", body, [q], 302)
    for i, (name, body, day, o, c) in enumerate(STRESS, len(docs)):
        yield from source_rows(
            {"id": name, "site": "library"}, i, "stress", body, [[day, o, c]], 401
        )


def availability_panel():
    from .range_scope import RESERVE

    for i, doc in enumerate(read(RESERVE)["sources"], 200):
        body = doc["body"]
        if [clock_value(m.group()) for m in CLOCK.finditer(body)] != doc["clocks"]:
            raise ValueError("Availability excerpt changed")
        yield from source_rows(
            doc, i, "availability-confirmation", body, doc["queries"], 601
        )
