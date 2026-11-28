"""Inspect the two completed fits independently of the original calibration selection."""

import argparse
from pathlib import Path

import torch

from src.admission import file_hash

from .corpus import DAYS, ROOT, write_json
from .listener_review import read
from .refine_voice import atomic_save
from .weekday_fit import DayReadout, data, parent_listener, predict
from .weekday_speakers import DESIGN
from .weekday_states import load


def export(run):
    cfg = read(DESIGN)
    banks = {
        part: data(run / (part + ".pt"), "cpu")
        for part in ("diagnostic", "fresh", "retention", "calibration")
    }
    selected = read(ROOT / "results/weekday-speakers-listener.json")["arms"]
    summary = {"parent": selected["parent"]}
    for arm in ("familiar", "varied"):
        model = parent_listener()
        chosen = load(run / arm / "listener.pt")
        same = all(torch.equal(chosen[k], v) for k, v in model.state_dict().items())
        path = run / arm / "last.pt"
        state = load(path)
        if (
            state["step"] != cfg["steps"]
            or state["provenance"]["arm"] != arm
            or state["provenance"]["design"] != file_hash(DESIGN)
        ):
            raise ValueError("The checkpoint is not the completed training endpoint")
        target = arm + "-final"
        head = DayReadout(model)
        head.load_state_dict(state["head"])
        head.install(model)
        out = run / target
        out.mkdir(exist_ok=True)
        weight = out / "listener.pt"
        if not weight.exists():
            atomic_save(model.state_dict(), weight)
        saved = load(weight)
        if not all(torch.equal(saved[k], v) for k, v in model.state_dict().items()):
            raise ValueError("Existing exported endpoint differs")
        measurements = {}
        for part, bank in banks.items():
            measurements[part], ids = predict(head, bank)
            if part in ("diagnostic", "fresh"):
                write_json(
                    run / f"{target}-{part}-predictions.json",
                    [
                        {"id": r["id"], "weekday": DAYS[i], "turns": r["turns"]}
                        for r, i in zip(bank[3], ids, strict=True)
                    ],
                )
        summary[target] = {
            "weights": file_hash(weight),
            "snapshot": file_hash(path),
            "step": state["step"],
            "selected_weights_equal_parent": same,
            "scores": measurements,
        }
    write_json(
        ROOT / "results/weekday-speakers-endpoints.json",
        {"arms": summary, "design": file_hash(DESIGN)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    export(p.parse_args().run)
