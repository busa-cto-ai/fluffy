"""Factor authority vocabulary and within-handbook clock roles at matched training cost."""

import argparse
import fcntl
from pathlib import Path

import torch
from torch.nn import functional as F

from src.admission import file_hash
from src.checkpoint import restore_checkpoint, save_checkpoint

from .binding_fit import features
from .clock_roles_data import DESIGN, PRIOR_RUN
from .corpus import ROOT, write_json
from .evidence import SpanPolicy
from .field_binding_data import PRIOR
from .listener_review import read
from .recorded_fields import READER
from .refine_voice import atomic_save
from .weekday_states import load

ARMS = ("narrow-repeat", "narrow-cross", "broad-repeat", "broad-cross")
START = PRIOR_RUN / "paired/reader.pt"


def draw_twins(rng, books, cross):
    if books % 2:
        raise ValueError("Training needs complete pairs of books")
    pair = torch.randint(books // 2, (24,), generator=rng)
    edit, field = (torch.randint(n, (24,), generator=rng).repeat(4) for n in (4, 3))
    even = 2 * pair
    book = torch.cat((even, even + 1, even, even + 1))
    first = book[: len(book) // 2] % 2
    role = torch.cat((first, 1 - first if cross else first))
    return book, edit, role, field


def fit(run, arm):
    width, pairing = arm.split("-")
    path = run / (width + ".pt")
    bank = load(path)
    x, status = bank["means"].float(), bank["status"]
    if not torch.equal(status[::2], status[1::2]):
        raise ValueError("Clock-role twins have different status targets")
    previous = load(PRIOR_RUN / "notice-means.pt")
    old, background, field_old, status_old = features(READER.parents[1], "cpu")
    rehearsal = torch.cat((old, previous["means"].flatten(0, 1).float()))
    role_y = torch.cat((status_old, previous["status"].repeat_interleave(2)))
    field_y = torch.cat(
        (field_old, (torch.arange(len(previous["status"])) % 3).repeat_interleave(2))
    )
    cfg = read(DESIGN)
    bundle = load(START)
    head = SpanPolicy.from_bundle(bundle).binding
    opt = torch.optim.AdamW(head.parameters(), lr=0.0003, weight_decay=0.005)
    prov = {
        k: file_hash(p)
        for k, p in {
            "start": START,
            "new": path,
            "rehearsal": PRIOR_RUN / "notice-means.pt",
            "older": READER.parents[1] / "authority-fit.pt",
            "background": PRIOR / "features.pt",
            "protocol": DESIGN,
            "trainer": Path(__file__),
        }.items()
    } | {"arm": arm}
    folder = run / arm
    folder.mkdir(exist_ok=True)
    ck = folder / "last.pt"
    start = restore_checkpoint(ck, head, opt, prov) if ck.exists() else 0
    for step in range(start + 1, cfg["steps"] + 1):
        rng = torch.Generator().manual_seed(cfg["seed"] + step)
        book, edit, role, field = draw_twins(rng, len(x), pairing == "cross")
        i = torch.randint(len(rehearsal), (48,), generator=rng)
        j = torch.randint(len(background), (48,), generator=rng)
        pos = torch.cat((x[book, edit, role, field], rehearsal[i]))
        loss = F.cross_entropy(head.field(pos), torch.cat((field, field_y[i])))
        loss += F.cross_entropy(
            head.status(torch.cat((pos, background[j]))),
            torch.cat((status[book, edit, field], role_y[i], torch.zeros_like(j))),
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = 0.00003 + 0.00027 * (1 - step / cfg["steps"])
        opt.step()
        if step % 500 == 0:
            save_checkpoint(ck, head, opt, step, prov)
    weights = bundle["weights"] | {
        "binding." + k: v for k, v in head.state_dict().items()
    }
    dest = folder / "reader.pt"
    if not dest.exists():
        atomic_save(bundle | {"weights": weights}, dest)
    exported = load(dest)["weights"]
    if exported.keys() != weights.keys() or any(
        not torch.equal(v, exported[k]) for k, v in weights.items()
    ):
        raise ValueError("Saved reader differs")
    changed = [
        k for k, v in weights.items() if not torch.equal(v, bundle["weights"][k])
    ]
    if set(changed) != {"binding." + k for k in head.state_dict()}:
        raise ValueError("Unexpected reader parameters changed")
    write_json(
        ROOT / f"results/clock-roles-fit-{arm}.json",
        {
            "provenance": prov,
            "updates": load(ck)["step"],
            "changed": changed,
            "trainable": sum(p.numel() for p in head.parameters()),
            "reader": file_hash(dest),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("arm", choices=ARMS)
    a = p.parse_args()
    with (a.run / (a.arm + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a.run, a.arm)
