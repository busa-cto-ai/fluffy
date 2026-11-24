"""Independent mathematical references for the owned policy (one session per batch)."""

import math

import torch
from torch.nn import functional as F

from fluffy.context import Pack, Role, Scene, Table
from fluffy.fixtures import sample
from fluffy.model import Config, Policy
from fluffy.text import Mark, Publisher, field


def close(actual, expected, tol=1e-10):
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def linear(x, layer):
    y = torch.einsum("...i,oi->...o", x, layer.weight)
    return y if layer.bias is None else y + layer.bias


def gru_step(x, h, layer, suffix):
    def gates(arg, name):
        return F.linear(
            arg,
            getattr(layer, "weight_" + name + suffix),
            getattr(layer, "bias_" + name + suffix),
        ).chunk(3, -1)

    ir, iz, iv = gates(x, "ih")
    hr, hz, hv = gates(h, "hh")
    z = (iz + hz).sigmoid()
    return z * h + (1 - z) * (iv + (ir + hr).sigmoid() * hv).tanh()


def recurrence(x, layer):
    h = x.new_zeros(layer.hidden_size)
    output = []
    for token in x:
        h = gru_step(token, h, layer, "_l0")
        output.append(h)
    return torch.stack(output)


def norm(x, layer):
    return (x - x.mean(-1, keepdim=True)) * (
        x.var(-1, unbiased=False, keepdim=True) + layer.eps
    ).rsqrt() * layer.weight + layer.bias


def temporal(x, block, offset):
    c = block.c
    head = c.width // c.heads
    q, k, v = (
        linear(norm(x, block.norm), block.qkv)
        .reshape(len(x), -1, head)
        .split([c.heads, c.kv_heads, c.kv_heads], dim=1)
    )
    # Rotate complex pairs independently. Each query head shares one K/V group.
    positions = torch.arange(offset, offset + len(x), dtype=x.dtype)
    freq = 10000 ** (-torch.arange(0, head, 2, dtype=torch.float32) / head)
    angles = torch.outer(positions, freq.to(x))
    rot = torch.polar(torch.ones_like(angles), angles)[:, None, :]

    def rotate(a):
        return torch.view_as_real(
            torch.view_as_complex(a.contiguous().reshape(len(x), -1, head // 2, 2))
            * rot
        ).flatten(-2)

    q, k = rotate(q), rotate(k)
    out = []
    for t in range(len(x)):
        lo = max(0, t + 1 - c.window)
        frame = []
        for i in range(c.heads):
            group = i // (c.heads // c.kv_heads)
            weights = (k[lo : t + 1, group] @ q[t, i] / math.sqrt(head)).softmax(0)
            frame.append(weights @ v[lo : t + 1, group])
        out.append(torch.cat(frame))
    y = x + linear(torch.stack(out), block.out)
    return y + linear(F.gelu(linear(norm(y, block.ff[0]), block.ff[1])), block.ff[3])


@torch.no_grad()
def speech_reference():
    m = Policy(Config(width=32, heads=4, embedding=12, memory=10, window=4)).double()
    c = m.c
    n = 13
    user = torch.randint(c.vocab, (n, c.books))
    prev = torch.roll(user, 1, 0)
    prev[0] = c.vocab + 1
    prev[3] = c.vocab
    status = torch.arange(n) % 4
    pending = torch.rand(n, 4, dtype=torch.float64)
    table = m.codes.weight.view(c.books, c.vocab + 2, c.embedding)

    def embed(ids):
        return sum(table[b, ids[:, b]] for b in range(c.books)) / math.sqrt(c.books)

    close(m.embed(user), embed(user))
    close(m.embed(prev), embed(prev))
    x = torch.cat((embed(user), embed(prev)), -1)
    dialogue = recurrence(x, m.dialogue)
    y = (
        linear(x, m.input)
        + linear(dialogue, m.from_dialogue)
        + m.status.weight[status]
        + linear(pending, m.pending)
    )
    for block in m.blocks:
        y = temporal(y, block, 7)
    y = norm(y, m.norm)
    actual, cache = m.core(user, prev, status, pending, 7)
    close(actual, y)
    close(cache[0][0, 0], dialogue[-1])
    chunks = []
    running = None
    for a, b in [(0, 1), (1, 6), (6, 8), (8, 13)]:
        out, running = m.core(
            user[a:b], prev[a:b], status[a:b], pending[a:b], 7 + a, running
        )
        chunks.append(out)
        for k, v in running[1]:
            assert (
                k.shape
                == v.shape
                == (c.kv_heads, min(c.window - 1, b), c.width // c.heads)
            )
    close(torch.cat(chunks), y)
    changed = user.clone()
    changed[8:] = (changed[8:] + 1) % c.vocab
    close(m.core(changed, prev, status, pending, 7)[0][:8], actual[:8])
    # Isolate the recurrent contribution past rollover with identical short-window K/V.
    reset = (torch.zeros_like(cache[0]), cache[1])

    def cont(hist):
        return m.core(user[:1], prev[:1], status[:1], pending[:1], 20, hist)[0]

    memory_delta = (cont(reset) - cont(cache)).abs().max().item()
    assert memory_delta > 1e-5
    voice, books = m.speech(y, user)
    close(voice, linear(y, m.voice))
    h = linear(y, m.depth_start)
    for b, layer in enumerate(m.book_heads):
        close(books[:, b], linear(h, layer))
        if b + 1 < c.books:
            h = gru_step(table[b, user[:, b]], h, m.depth, "")
    for b in range(c.books):
        altered = user.clone()
        altered[:, b] = (altered[:, b] + 1) % c.vocab
        new = m.speech(y, altered)[1]
        close(new[:, : b + 1], books[:, : b + 1])
        if b + 1 < c.books:
            assert not torch.equal(new[:, b + 1], books[:, b + 1])
    return {
        "ticks": n,
        "max_reference_error": (actual - y).abs().max().item(),
        "isolated_recurrent_state_delta": memory_delta,
    }


def read(state, module, bank):
    if bank is None:
        return state
    q = linear(state, module.q)
    mix = F.scaled_dot_product_attention(q[None], bank.k[None], bank.v[None])[0]
    return state + torch.sigmoid(linear(state, module.gate)) * linear(mix, module.out)


@torch.no_grad()
def text_reference():
    from dataclasses import replace

    m = Policy(Config()).double()
    e = m.text
    p = Publisher(e)
    pack = Pack(sample()["pack"])
    first, second = pack.search("access", 32, 32)
    role = Role(1, "Use plain English.", "Door means public entrance.")
    r = pack.read(first, "overview", 0, 96)
    scene = Scene(
        role, (), (r,), (Table(0, "access", (first, second)),) + (None,) * 7, 0
    )
    ctx = p.encode(scene)

    def states(tokens):
        return recurrence(e.tokens.weight[list(tokens)], e.gru)

    def summary(tokens):
        h = states([*tokens, Mark.END])
        return (h[-1] + h.mean(0)) / 2

    def desc(row):
        tokens = [Mark.TITLE, *row.title.encode(), Mark.PREVIEW, *row.preview.encode()]
        for s in row.sections:
            tokens.extend([Mark.SECTION, *s.encode()])
        return summary(tokens)

    enc = e.passage_encoder
    ids, segments, body = enc.inputs(r, m.c.excerpt_bytes, pinned=False)
    hidden = enc.bert.embeddings(input_ids=ids, token_type_ids=segments)
    # Explicit reference for unmasked, bidirectional BERT attention at both layers.
    for layer in enc.bert.encoder.layer:
        attn = layer.attention.self

        q, keys, values = (
            linear(hidden, proj)
            .unflatten(-1, (attn.num_attention_heads, -1))
            .transpose(1, 2)
            for proj in (attn.query, attn.key, attn.value)
        )
        weights = ((q @ keys.transpose(-1, -2)) / math.sqrt(q.size(-1))).softmax(-1)
        mixed = (weights @ values).transpose(1, 2).reshape_as(hidden)
        mid = layer.attention.output.LayerNorm(
            hidden + linear(mixed, layer.attention.output.dense)
        )
        hidden = layer.output.LayerNorm(
            mid
            + linear(F.gelu(linear(mid, layer.intermediate.dense)), layer.output.dense)
        )
    k, v = linear(hidden[0, body], enc.kv).chunk(2, -1)
    close(k, ctx.working.k)
    close(v, ctx.working.v)
    assert ctx.working.ranges == ((r.identity, 0, len(k)),)
    assert k.shape == (body.stop - body.start, m.c.embedding) and len(k) > 1
    rk, rv = linear(
        states(
            [
                Mark.ROLE,
                *role.instruction.encode(),
                Mark.CONCEPT,
                *role.concepts.encode(),
            ]
        ),
        e.role_kv,
    ).chunk(2, -1)
    close(rk, ctx.standing.k)
    close(rv, ctx.standing.v)
    assert ctx.standing is ctx.role_only
    pooled = (desc(first) + desc(second)) / 2
    tk, tv = linear(
        torch.cat((summary([Mark.QUERY, *b"access"]), pooled)), e.table_kv
    ).chunk(2, -1)
    close(ctx.tables[0].key, tk)
    close(ctx.tables[0].value, tv)
    close(
        ctx.tables[0].doc_keys,
        linear(torch.stack((desc(first), desc(second))), e.doc_key),
    )
    z = torch.randn(1, m.c.width, dtype=torch.double)
    speech, action, op = m.branches(z, ctx)
    close(
        speech,
        read(z, m.standing, ctx.standing) + (read(z, m.evidence, ctx.working) - z),
    )
    direct = read(
        read(z, m.standing, ctx.role_only), m.directory, m.directory_bank(ctx)[0]
    )
    close(action, direct)
    close(op, linear(direct, m.action))
    # Changing one source ID with identical description, section and content changes both K and V.
    changed = replace(r, row=replace(first, source="other"))
    alt = p.encode(replace(scene, working=(changed,)))
    assert not torch.equal(ctx.working.k, alt.working.k) and not torch.equal(
        ctx.working.v, alt.working.v
    )
    close(m.branches(z, alt)[1], action)
    assert not torch.equal(m.branches(z, alt)[0], speech)
    preview_only = replace(
        r, row=replace(first, preview="different discovery metadata")
    )
    preview_bank = p.encode(replace(scene, working=(preview_only,))).working
    close(preview_bank.k, ctx.working.k)
    close(preview_bank.v, ctx.working.v)
    pin = p.encode(replace(scene, pins=(r,), working=()))
    assert len(pin.standing.ranges) == 2 and pin.working is None
    close(m.branches(z, pin)[1], action)
    assert pin.role_only is ctx.role_only and pin.tables[0] is ctx.tables[0]
    assert p.encode(pin.scene).standing is pin.standing
    blank = p.encode(Scene(Role(0, "", "")))
    assert m.evidence(z, None) is z
    close(m.branches(z, blank)[0], z)
    close(m.branches(z, blank)[1], z)
    assert torch.isneginf(m.branches(z, blank)[2][0, 2])
    # A single late byte alters available evidence on the first published read.
    new = p.encode(replace(scene, working=(replace(r, text=r.text[:-1] + "!"),)))
    assert not torch.allclose(new.working.k[0], ctx.working.k[0])
    assert not torch.allclose(new.working.v[0], ctx.working.v[0])
    assert not torch.equal(m.branches(z, new)[0], speech)
    assert field(Mark.TITLE, "a€", 3) == [Mark.TITLE, 97, Mark.TRUNCATED]
    assert field(Mark.PREVIEW, None, 2) != field(Mark.PREVIEW, "", 2)
    return {
        "passage_shape": list(k.shape),
        "body_token_count": body.stop - body.start,
        "first_key_delta_after_suffix_swap": float(
            (new.working.k[0] - k[0]).abs().max()
        ),
        "first_value_delta_after_suffix_swap": float(
            (new.working.v[0] - v[0]).abs().max()
        ),
        "role_shape": list(rk.shape),
        "max_value_projection_error": (v - ctx.working.v).abs().max().item(),
        "candidate_key_separation": (
            ctx.tables[0].doc_keys[0] - ctx.tables[0].doc_keys[1]
        )
        .abs()
        .max()
        .item(),
    }
