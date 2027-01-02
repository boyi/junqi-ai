"""Separate the choice of supervision, additional features and auxiliary losses."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from junqi.models import delta209 as model
from junqi.models import pace210
from scripts import fit209

VARIANTS = {
    "simulated": ("synth", model.WIDTH, False),
    "referee": ("y", model.WIDTH, False),
    "race": ("y", pace210.WIDTH, False),
    "plain_aux": ("y", model.WIDTH, True),
    "race_aux": ("y", pace210.WIDTH, True),
}


def load(path, width=pace210.WIDTH):
    state = torch.load(path, map_location="cpu", weights_only=True)
    nets = nn.ModuleList(model.Delta(width) for _ in model.SEEDS)
    nets.load_state_dict(state, strict=True)
    if not all(torch.isfinite(t).all() for t in nets.state_dict().values()):
        raise ValueError("invalid checkpoint")
    return nets.eval()


def read(path):
    with np.load(path, allow_pickle=False) as table:
        d = dict(table)
    tr, val, held = fit209.split(d["group"])
    n = len(tr)
    if (
        d["keys"].shape != (n, 2)
        or d["old"].shape != (n,)
        or not np.isin(d["old"], [0, 1]).all()
        or d["x"].shape != (n, pace210.WIDTH)
        or not np.isfinite(d["x"]).all()
        or len(set(map(tuple, d["keys"]))) != n
    ):
        raise ValueError("invalid decision table")
    for a in (d["y"], d["synth"]):
        if (
            a.shape != (n, 7)
            or not np.isfinite(a).all()
            or np.abs(a).max() > 1
            or not np.array_equal(a[:, 0], a[:, 1] - a[:, 2])
        ):
            raise ValueError("invalid supervision")
    # Four archived games per opening group, regardless of how many players
    # had a decision and how many games had no such decision.
    groups = d["keys"][:, 0] // 4
    distinct = [set(groups[mask]) for mask in (tr, val, held)]
    if sum(map(len, distinct)) != len(set(groups)):
        raise ValueError("shared group across splits")
    return d, tr, val, held


def fit(table, folder):
    data, tr, val, _ = read(table)
    folder.mkdir()
    for name, (label, width, aux) in VARIANTS.items():
        x, y = [torch.from_numpy(z.copy()) for z in (data["x"][:, :width], data[label])]
        epoch, loss, nets = fit209.train(x, y, tr, val, aux)
        path = folder / f"{name}.pt"
        with path.open("xb") as f:
            torch.save(nets.state_dict(), f)
        with torch.no_grad():
            if not torch.equal(
                model.predict(nets, x[val]), model.predict(load(path, width), x[val])
            ):
                raise ValueError("inconsistent saved predictor")
        print(
            json.dumps({"model": name, "epoch": epoch, "validation": loss}), flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("table", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    fit(a.table, a.folder)
