"""Exercise address resolution, leases, publication cutoffs and actual worker scheduling."""

from copy import deepcopy
from dataclasses import replace
from math import sqrt
from threading import Event

import torch

from fluffy.context import STATUS, Ledger, Pack, Role, resolve
from fluffy.fixtures import sample
from fluffy.model import Config, Policy
from fluffy.query import EOS
from fluffy.stream import Stream, usable
from fluffy.text import Publisher
from fluffy.trajectory import Observation, compile_session, segment

from .tensors import close, gru_step, linear


def rejects(fn, error=ValueError):
    try:
        fn()
    except error:
        return
    raise AssertionError("Invalid input accepted")


@torch.no_grad()
def addresses():
    m = Policy(Config()).double()
    base = sample()["pack"]
    row = base["documents"][0]
    data = {
        "scope": "library",
        "documents": [
            row | {"id": f"d{i:02d}", "preview": f"Edition {i}"} for i in range(32)
        ],
    }
    pack = Pack(data)
    ld = Ledger(pack, m.c, Role(1, "Assist.", ""))
    rows = pack.search("access", 32, 99)
    search = {"op": "SEARCH", "query": "access", "limit": 32}

    def issue():
        return ld.issue(1, 0, ld.scene)

    def publish(req):
        return ld.complete(req, search, [rows[0], *rows], 1)

    first, second = issue(), issue()
    rejects(issue)
    assert publish(second) and publish(first)
    for _ in range(6):
        assert publish(issue())
    pub = Publisher(m.text)
    ctx = pub.encode(ld.scene)
    z = torch.randn(1, m.c.width, dtype=torch.double)
    u = m.branches(z, ctx)[1]
    sk = torch.stack(
        [t.key + m.search_age.weight[7 - i] for i, t in enumerate(ctx.tables)]
    )

    def scores(proj, k):
        return torch.einsum("d,nd->n", linear(u, proj)[0], k) / sqrt(m.c.embedding)

    expected_search = scores(m.search_pointer, sk)
    for addr in range(256):
        s, d = divmod(addr, 32)
        sec = rows[d].sections[-1]
        assert resolve(ctx.scene, addr, sec) == rows[d]
        packed, label, (slog, dlog, section), idx = m.read_choice(u, ctx, addr, sec)
        assert (packed, label, idx) == (addr, sec, len(rows[d].sections) - 1)
        close(slog, expected_search)
        close(dlog, scores(m.doc_pointer, ctx.tables[s].doc_keys))
        close(section, scores(m.section_pointer, ctx.tables[s].sections[d]))
    # Exchange the positions of two complete descriptions. Selection follows the content.
    old = ctx.scene.tables[0]
    new = replace(old, rows=tuple(reversed(old.rows)))
    rev = pub.encode(replace(ctx.scene, tables=(new, *ctx.scene.tables[1:])))
    u2 = m.branches(z, rev)[1]
    close(u2, u)
    logits = m.read_choice(u, ctx, 0, sec)[2][1]
    close(m.read_choice(u2, rev, 0, sec)[2][1], logits.flip(0))
    assert logits.max() - logits.min() > 1e-6
    cmd = {"op": "READ", "address": 0, "section": sec}
    read = ld.issue(2, 1, ld.scene)
    passage = pack.read(rows[0], sec, 1, 96)
    assert publish(issue()) and ld.scene.tables[0].generation == 8
    assert ld.complete(read, cmd, passage, 2) and not ld.scene.pins
    ld.pin(passage.identity, 3, valid_until=120)
    # One held search can be overtaken by eight successes in the other worker slot.
    late = issue()
    for _ in range(8):
        assert publish(issue())
    assert (
        not publish(late)
        and ld.scene.tables[late.generation % 8].generation == late.generation + 8
    )
    ld.replace_pack(
        Pack(data | {"documents": [r for r in data["documents"] if r["id"] != "d01"]})
    )
    view = ld.refresh(5)
    table = view.tables[0]
    assert table.rows[1] is None and table.rows[2] == rows[2]
    masked = pub.encode(view)
    assert torch.isneginf(m.read_choice(u, masked, 0, sec)[2][1][1])
    rejects(lambda: m.read_choice(u, masked, 1, sec))
    assert len(ld.scene.pins) == 1
    ld.refresh(100)
    assert not ld.scene.working and ld.scene.pins
    ld.revise()
    assert all(t is None for t in ld.scene.tables) and ld.scene.pins
    ld.refresh(120)
    assert not ld.scene.pins
    return {
        "addresses_checked": 256,
        "retained_searches": 8,
        "document_slots": 32,
        "pointer_score_span": (logits.max() - logits.min()).item(),
    }


@torch.no_grad()
def query_grammar():
    m = Policy(Config()).double()
    z = torch.randn(1, m.c.width, dtype=torch.double)
    for q in ("a", "aé漢😀", "x" * 256):
        actual, logits = m.query(z, q)
        assert actual == q
        h = linear(z, m.query.init)
        toks = [*q.encode(), EOS]
        for i, t in enumerate(toks):
            prev = 257 if i == 0 else toks[i - 1]
            h = gru_step(m.query.tokens.weight[prev], h, m.query.cell, "")
            raw = linear(h, m.query.out)[0]
            mask = logits[i].isfinite()
            close(logits[i, mask], raw[mask])
            assert mask[t]
        assert not logits[0, EOS].isfinite() and logits[-1, EOS].isfinite()
    for bad in ("", "   ", "a\nb", "x" * 257, "\u00a0"):
        rejects(lambda bad=bad: m.query(z, bad))
    text, logits = m.query(z, cap=12)
    assert 1 <= len(text.encode()) <= 12 and text.strip() and logits[-1, EOS].isfinite()
    return {"max_tested_query_bytes": 256, "greedy_query_bytes": len(text.encode())}


def cutoff_training():
    s = sample()
    c = Config()
    batch = compile_session(s, c)
    obs = batch["observations"]
    assert (batch["previous"][0] == c.vocab + 1).all()
    close(
        batch["previous"][1:],
        torch.where(s["active"][:, None], s["assistant"].long(), c.vocab)[:-1],
    )
    assert (
        not obs[11].scene.working and obs[12].scene.working and not obs[12].scene.pins
    )
    assert obs[13].scene.pins and obs[20].scene.pins and not obs[20].scene.working
    assert (
        obs[20].scene.role == obs[19].scene.role
        and obs[26].scene.role != obs[25].scene.role
    )
    assert obs[1].descriptors == () and obs[2].descriptors[0]
    empty = replace(obs[12].scene, working=())
    delayed = compile_session(s | {"visible": {12: empty.serial()}}, c)
    assert delayed["observations"][12].status == STATUS.index("encoding")
    assert delayed["observations"][13] == obs[13]
    rejects(lambda: compile_session(s | {"visible": {11: obs[12].scene.serial()}}, c))
    rejects(lambda: compile_session(s | {"user": s["user"].float() + 0.5}, c))
    # A new version invalidates both working and retained references; the role survives.
    updated = deepcopy(s["pack"])
    updated["documents"][1]["version"] += 1
    change = {"kind": "pack", "pack": updated, "tick": 14}
    # Stop the example before any later annotation that requires the obsolete version.
    shortened = {
        **s,
        **{k: s[k][:19] for k in ("user", "assistant", "active")},
        "actions": s["actions"][:4],
        "events": [e for e in s["events"] if e["tick"] < 19] + [change],
    }
    ob = compile_session(shortened, c)["observations"][14]
    assert (
        not ob.scene.pins
        and not ob.scene.working
        and ob.scene.role == obs[13].scene.role
    )
    return {"fixture_ticks": len(obs), "read_first_visible": 12, "correction_tick": 20}


@torch.inference_mode()
def stream_replay():
    # The harness drives only command choice and release times. Production model,
    # request binding, publisher and greedy speech heads run on their normal paths.
    s = sample()
    pack = Pack(s["pack"])
    role = Role(**s["role"])
    m = Policy(Config()).eval()
    c = m.c
    search = {
        "op": "SEARCH",
        "scope": pack.scope,
        "query": "access",
        "limit": 4,
        "filters": {},
    }
    entered, release = Event(), Event()

    def worker(*args):
        entered.set()
        assert release.wait(10)
        return Stream.execute_local(*args)

    stream = Stream(m, pack, role, execute=worker, clock_events=True)
    observations, users, generated, activity = [], [], [], []
    recorded = []

    def step(cmd=None, revision=False):
        user = s["user"][len(users)].long()
        codes, active, _ = stream.step(
            user, revision, command=cmd, dispatch=cmd is not None
        )
        scene, status, pending, desc, busy, _, _, op, voice, books = stream.last
        observations.append(Observation(scene, status, pending, tuple(desc), busy))
        recorded.append((voice, books, op))
        users.append(user)
        generated.append(codes[0])
        activity.append(active)
        return scene

    def finish_jobs():
        for future in stream.futures:
            future.result(timeout=10)

    def publish():
        step()
        # A previous generation can still be packing when this result arrives.
        for _ in range(3):
            if stream.packing:
                stream.packing.result(timeout=10)
            view = step()
            if stream.encoded.scene is stream.ledger.scene:
                return view
        raise AssertionError("Publication did not settle")

    ready, unblock = Event(), Event()
    try:
        step(search)
        assert entered.wait(10)
        step(search)
        step()
        assert observations[-1].busy and not any(observations[-1].scene.tables)
        release.set()
        finish_jobs()
        scene = publish()
        assert scene.tables[0] and scene.tables[1]
        read = {"op": "READ", "address": 1, "section": "exceptions", "window": 1}
        # Stall K/V creation after a validated READ. Voice ticks must continue.
        encode = stream.publisher.encode

        def held(view):
            if view.working:
                ready.set()
                assert unblock.wait(10)
            return encode(view)

        stream.publisher.encode = held
        step(read)
        finish_jobs()
        step()
        assert ready.wait(10)
        for _ in range(3):
            assert not step().working
            assert observations[-1].status == STATUS.index("encoding")
        unblock.set()
        stream.packing.result(timeout=10)
        with_result = step()
        assert len(with_result.working) == 1
        stream.ledger.pin(with_result.working[0].identity, stream.tick, 100)
        publish()
        assert observations[-1].scene.pins
        # Revoke while a READ is held, then force a revision before the future returns.
        release.clear()
        entered.clear()
        step(read)
        assert entered.wait(10)
        new = step(revision=True)
        assert not new.working and not any(new.tables) and new.pins and not activity[-1]
        release.set()
        finish_jobs()
        assert not step().working
        # Verify immediate fallback also removes a revoked pin before repacking.
        previous = stream.encoded
        stream.ledger.replace_pack(Pack({"scope": "library", "documents": []}))
        now = stream.ledger.refresh(stream.tick)
        fallback = usable(previous, now)
        assert not fallback.scene.pins and fallback.standing is fallback.role_only
    finally:
        unblock.set()
        release.set()
        stream.close()
    assistant = torch.stack(generated)
    active = torch.tensor(activity).long()
    committed = torch.where(active[:, None].bool(), assistant, c.vocab)
    batch = {
        "user": torch.stack(users),
        "previous": torch.cat(
            (torch.full_like(assistant[:1], c.vocab + 1), committed[:-1])
        ),
        "assistant": assistant,
        "active": active,
        "observations": observations,
        "actions": [None] * len(users),
    }
    outputs, _, _, _ = segment(m, batch, 0, len(users))
    for axis, actual in enumerate(outputs):
        expected = torch.cat([r[axis] for r in recorded])
        close(actual, expected, 5e-5)
    return {
        "stream_ticks": len(users),
        "ticks_while_read_encoding_held": 3,
        "max_codec_logit_error": (outputs[1] - torch.cat([r[1] for r in recorded]))
        .abs()
        .max()
        .item(),
    }


@torch.no_grad()
def context_interventions():
    """Swap a late exception, role or directory with the rest of a trajectory fixed."""
    s = sample()
    m = Policy(Config()).eval()
    alternative = deepcopy(s["pack"])
    alternative["documents"][1]["sections"]["exceptions"] = (
        "Members are exempt on Thursdays."
    )
    original = compile_session(s, m.c)
    swapped = compile_session(s | {"pack": alternative}, m.c)
    n = len(s["user"])
    base = segment(m, original, 0, n)[0]
    alt = segment(m, swapped, 0, n)[0]
    for a, b in zip(base, alt, strict=True):
        close(a[:12], b[:12])
    close(
        base[2], alt[2]
    )  # The matched committed speech and status keep the action branch fixed.
    assert not torch.equal(base[1][12], alt[1][12])
    assert not torch.equal(
        base[1][20], alt[1][20]
    )  # Explicit pin survives the correction.
    obs = original["observations"][20]
    assert obs.scene.pins and not obs.scene.working and not any(obs.scene.tables)
    pub = Publisher(m.text)
    ctx = pub.encode(obs.scene)
    state = torch.randn(1, m.c.width)
    speech, action, _ = m.branches(state, ctx)
    unpinned = pub.encode(replace(obs.scene, pins=()))
    changed_role = pub.encode(
        replace(obs.scene, role=Role(2, "Use formal language.", ""))
    )
    assert not torch.equal(m.branches(state, unpinned)[0], speech)
    close(m.branches(state, unpinned)[1], action)
    for a, b in zip((speech, action), m.branches(state, changed_role)[:2], strict=True):
        assert not torch.equal(a, b)
    full = pub.encode(original["observations"][17].scene)
    assert len(full.working.ranges) == 2
    k, v = full.working.k, full.working.v
    perm = torch.arange(len(k) - 1, -1, -1)
    close(
        m.evidence(state, full.working),
        m.evidence(state, replace(full.working, k=k[perm], v=v[perm])),
        1e-6,
    )
    queries = m.evidence.q(torch.cat((state, -state)))
    weights = (queries @ k.T / sqrt(k.size(-1))).softmax(-1)
    close(weights.sum(-1), torch.ones(2), 1e-6)
    assert weights.shape == (2, len(k)) and not torch.equal(weights[0], weights[1])
    # Publishing an unrelated directory change must reuse the packed passage allocation.
    other = pub.encode(replace(full.scene, tables=(None,) * 8))
    assert full.working is other.working
    return {
        "first_changed_codec_tick": 12,
        "changed_codec_logits_after_revision": True,
        "shared_working_kv_positions": len(k),
        "query_weight_delta_same_keys": (weights[0] - weights[1]).abs().max().item(),
    }


def failures():
    from fluffy.context import Scene

    s = sample()
    pack = Pack(s["pack"])
    ld = Ledger(pack, Config(), Role(**s["role"]))
    req = ld.issue(1, 0, ld.scene)
    search = {
        "op": "SEARCH",
        "scope": pack.scope,
        "query": "access",
        "limit": 4,
        "filters": {},
    }
    rejects(
        lambda: Stream.execute_local(pack, search | {"scope": "other"}, req, 0, 8, 96),
        PermissionError,
    )
    for update in ({"limit": True}, {"limit": 33}, {"query": " "}, {"extra": 1}):
        rejects(
            lambda update=update: Stream.execute_local(
                pack, search | update, req, 0, 8, 96
            )
        )
    assert ld.complete(req, search, (), 1) and ld.status == "empty"
    for i, reason in enumerate(("denied", "timeout", "malformed", "failure")):
        req = ld.issue(1, 2 + i, ld.scene)
        assert not ld.complete(req, None, None, 3 + i, reason) and ld.status == reason
        assert not ld.pending and not ld.scene.working
    pending = ld.issue(1, 10, ld.scene)
    ld.revise()
    assert not ld.complete(pending, search, pack.search("access", 4, 40), 11)
    assert ld.scene == Scene(Role(**s["role"]), revision=1)
    return {"typed_failures": 4, "superseded_search_discarded": True}
