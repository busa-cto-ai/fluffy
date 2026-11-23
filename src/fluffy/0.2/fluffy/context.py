"""Immutable model observations and the session-local, validated retrieval ledger."""

from dataclasses import asdict, dataclass, replace
from types import MappingProxyType


def bounded(text, size):
    return text.encode("utf-8")[:size].decode("utf-8", errors="ignore")


@dataclass(frozen=True)
class Candidate:
    source: str
    version: int
    title: str
    preview: str | None
    sections: tuple[str, ...]
    expires: int


@dataclass(frozen=True)
class Passage:
    scope: str
    row: Candidate
    section: str
    text: str
    truncated: bool
    expires: int

    @property
    def identity(self):
        return self.scope, self.row.source, self.row.version, self.section


@dataclass(frozen=True)
class Role:
    version: int
    instruction: str
    concepts: str


@dataclass(frozen=True)
class Table:
    generation: int
    query: str
    rows: tuple[Candidate | None, ...]


@dataclass(frozen=True)
class Scene:
    role: Role
    pins: tuple[Passage, ...] = ()
    working: tuple[Passage, ...] = ()
    tables: tuple[Table | None, ...] = (None,) * 8
    generation: int = -1
    revision: int = 0

    def serial(self):
        return asdict(self)

    @classmethod
    def load(cls, raw):
        def row(r):
            return Candidate(**(r | {"sections": tuple(r["sections"])}))

        def passage(p):
            return Passage(**(p | {"row": row(p["row"])}))

        tables = tuple(
            Table(
                t["generation"],
                t["query"],
                tuple(row(r) if r else None for r in t["rows"]),
            )
            if t
            else None
            for t in raw["tables"]
        )
        scene = cls(
            Role(**raw["role"]),
            tuple(map(passage, raw["pins"])),
            tuple(map(passage, raw["working"])),
            tables,
            raw["generation"],
            raw["revision"],
        )
        if len(tables) != 8 or any(
            t
            and (
                t.generation % 8 != i
                or not 0 <= scene.generation - t.generation < 8
                or len(t.rows) > 32
            )
            for i, t in enumerate(tables)
        ):
            raise ValueError("Invalid captured search directory")
        return scene


def resolve(scene, address, section):
    if type(address) is not int or not 0 <= address < 256:
        raise ValueError("READ address outside one byte")
    table = scene.tables[address >> 5]
    slot = address & 31
    row = table.rows[slot] if table and slot < len(table.rows) else None
    if row is None or section not in row.sections:
        raise ValueError("Unavailable document or section at launch")
    return row


class Pack:
    """Immutable copy of the session's authorized catalog. Replace on access/version changes."""

    def __init__(self, data):
        self.scope = data["scope"]
        self.docs = MappingProxyType(
            {
                d["id"]: MappingProxyType(
                    dict(d, sections=MappingProxyType(dict(d["sections"])))
                )
                for d in data["documents"]
            }
        )
        if len(self.docs) != len(data["documents"]) or not self.scope:
            raise ValueError("Expected unique document identities and a scope")
        for d in self.docs.values():
            if (
                type(d["version"]) is not int
                or not 1 <= len(d["sections"]) <= 4
                or any(not name or len(name.encode()) > 32 for name in d["sections"])
            ):
                raise ValueError("Invalid document version or section catalog")

    def allows(self, row, tick):
        doc = self.docs.get(row.source)
        return (
            tick < row.expires
            and doc is not None
            and doc["version"] == row.version
            and row.title == doc["title"]
            and row.preview == doc.get("preview")
            and bool(row.sections)
            and all(s in doc["sections"] for s in row.sections)
        )

    @staticmethod
    def validate_query(query, limit):
        if (
            not isinstance(query, str)
            or not 1 <= len(query.encode()) <= 256
            or not query.strip()
            or type(limit) is not int
            or not 1 <= limit <= 32
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in query)
        ):
            raise ValueError("Invalid SEARCH arguments")

    def search(self, query, limit, expires):
        self.validate_query(query, limit)
        words = set(query.casefold().split())
        ranked = []
        for d in self.docs.values():
            fields = (
                " ".join((d["title"], d.get("preview") or "", d["id"]))
                .casefold()
                .split()
            )
            score = len(words.intersection(fields))
            if score:
                ranked.append((-score, d["id"], d))
        return tuple(
            Candidate(
                d["id"],
                d["version"],
                d["title"],
                d.get("preview"),
                tuple(d["sections"]),
                expires,
            )
            for _, _, d in sorted(ranked)[:limit]
        )

    def read(self, row, section, tick, byte_limit):
        if not self.allows(row, tick) or section not in row.sections:
            raise PermissionError("Source version or section unavailable")
        raw = self.docs[row.source]["sections"][section]
        text = bounded(raw, byte_limit)
        if not text:
            raise ValueError("Empty passage")
        return Passage(self.scope, row, section, text, raw != text, row.expires)


@dataclass(frozen=True)
class Request:
    id: int
    revision: int
    generation: int
    op: int
    tick: int
    scene: Scene


STATUS = (
    "idle",
    "pending",
    "hits",
    "evidence",
    "empty",
    "failure",
    "denied",
    "timeout",
    "superseded",
    "backpressure",
    "malformed",
    "encoding",
)


def visible_status(status, scene, view):
    if status == "evidence" and not scene.working:
        return "idle"
    if status == "hits" and not any(t and any(t.rows) for t in scene.tables):
        return "empty"
    if status == "evidence" and scene.working != view.working:
        return "encoding"
    if status == "hits" and scene.tables != view.tables:
        return "encoding"
    return status


class Ledger:
    """Single audio-loop writer. Tensor encoding is handled by a separate publisher."""

    def __init__(self, pack, config, role):
        self._pack, self.config = pack, config
        self._checked_scene = None
        self._next_expiry = 0
        self.scene = Scene(role)
        self.revision = self.sequence = 0
        self.pending = {}
        self.status = "idle"

    @property
    def pack(self):
        return self._pack

    def replace_pack(self, pack):
        if pack.scope != self.pack.scope:
            raise ValueError("Scope change requires a new session")
        for identity, doc in pack.docs.items():
            old = self.pack.docs.get(identity)
            if old and doc != old and doc["version"] <= old["version"]:
                raise ValueError("Changed source requires a newer version")
        self._pack = pack
        self._checked_scene = None

    def issue(self, op, tick, observed):
        if op not in (1, 2) or len(self.pending) >= 2:
            raise ValueError("Unavailable tool slot")
        generation = self.scene.generation + (op == 1)
        self.sequence += 1
        req = Request(self.sequence, self.revision, generation, op, tick, observed)
        self.pending[req.id] = req
        if op == 1:
            tables = list(self.scene.tables)
            tables[generation % 8] = None
            self.scene = replace(
                self.scene, generation=generation, tables=tuple(tables)
            )
        self.status = "pending"
        return req

    def complete(self, req, command, result, tick, failure=None):
        if req.revision != self.revision or self.pending.pop(req.id, None) != req:
            return False
        if req.op == 1 and self.scene.generation - req.generation >= 8:
            return False
        if failure:
            self.status = failure
            return False
        if req.op == 1:
            rows = []
            seen = set()
            for row in result:
                key = row.source, row.version
                if key not in seen and self.pack.allows(row, tick):
                    rows.append(row)
                    seen.add(key)
                    if len(rows) == command["limit"]:
                        break
            tables = list(self.scene.tables)
            tables[req.generation % 8] = Table(
                req.generation, command["query"], tuple(rows)
            )
            self.scene = replace(self.scene, tables=tuple(tables))
            self.status = "hits" if rows else "empty"
        else:
            bound = resolve(req.scene, command["address"], command["section"])
            if (
                result.row != bound
                or result.section != command["section"]
                or result.scope != self.pack.scope
                or result.expires <= tick
                or not self.pack.allows(bound, tick)
            ):
                self.status = "denied"
                return False
            kept = tuple(p for p in self.scene.working if p.identity != result.identity)
            self.scene = replace(
                self.scene, working=(kept + (result,))[-self.config.records :]
            )
            self.status = "evidence"
        return True

    def revise(self):
        self.revision += 1
        self.pending.clear()
        self.scene = Scene(self.scene.role, self.scene.pins, revision=self.revision)
        self.status = "superseded"

    def pin(self, identity, tick, valid_until=None):
        self.refresh(tick)
        passage = next((p for p in self.scene.working if p.identity == identity), None)
        if passage is None:
            raise ValueError("Pin requires an eligible working passage")
        if valid_until is not None:
            if valid_until <= tick:
                raise ValueError("Pin has expired")
            # Explicit revalidation can give a retained source an independent lease.
            passage = replace(
                passage,
                expires=valid_until,
                row=replace(passage.row, expires=valid_until),
            )
        keep = tuple(p for p in self.scene.pins if p.identity != identity)
        self.scene = replace(self.scene, pins=(keep + (passage,))[-self.config.pins :])

    def set_role(self, role):
        if role.version <= self.scene.role.version:
            raise ValueError("Role version must increase")
        self.scene = replace(self.scene, role=role)

    def refresh(self, tick):
        if self.scene is self._checked_scene and tick < self._next_expiry:
            return self.scene

        def eligible(p):
            return (
                p.scope == self.pack.scope
                and p.expires > tick
                and self.pack.allows(p.row, tick)
            )

        pins = tuple(p for p in self.scene.pins if eligible(p))
        working = tuple(p for p in self.scene.working if eligible(p))
        tables = []
        for table in self.scene.tables:
            if table is not None:
                rows = tuple(
                    r if r and self.pack.allows(r, tick) else None for r in table.rows
                )
                if rows != table.rows:
                    table = replace(table, rows=rows)
            tables.append(table)
        if (pins, working, tuple(tables)) != (
            self.scene.pins,
            self.scene.working,
            self.scene.tables,
        ):
            self.scene = replace(
                self.scene, pins=pins, working=working, tables=tuple(tables)
            )
        deadlines = [p.expires for p in (*pins, *working)]
        deadlines.extend(r.expires for t in tables if t for r in t.rows if r)
        self._next_expiry = min(deadlines, default=float("inf"))
        self._checked_scene = self.scene
        return self.scene
