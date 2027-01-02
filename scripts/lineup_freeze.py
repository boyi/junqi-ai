"""Export inference parameters only. No training positions or opponents."""

import argparse
import json
from pathlib import Path

from junqi.models.lineup import RANKS, SCALE, WIDTH
from scripts import lineup_balance as balance
from scripts import lineup_fit as fit


def export(model, adjusted):
    if model != adjusted.base:
        raise ValueError("wrong price model")
    d = {
        "width": WIDTH,
        "scale": SCALE,
        "ranks": RANKS,
        "extended": model.extended,
        "weights": model.weights,
        "cost": adjusted.cost,
    }
    return (
        "{\n" + ",\n".join(f'  "{k}": {json.dumps(v)}' for k, v in d.items()) + "\n}\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("price", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    model = fit.load(a.model)
    data = export(model, balance.load(model, a.price))
    with a.output.open("x") as f:
        f.write(data)
