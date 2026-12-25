"""Match intervention count on validation predictions only, without rewards."""

import json
from pathlib import Path
import sys

import torch

from junqi.training.storage import records, save
from scripts.worlds import net


def threshold(scores, count):
    if not 0 < count < len(scores):
        raise ValueError("cannot match an extreme rate")
    ranked = scores.sort(descending=True).values
    cut = float((ranked[count - 1] + ranked[count]) / 2)
    if int((scores > cut).sum()) != count:
        raise ValueError("tied predictions at cutoff")
    return cut


@torch.no_grad()
def calibrate(root, dest):
    torch.set_num_threads(1)
    split = json.loads((root / "source.json").read_text())["games"] * 7 // 8
    x = torch.tensor(
        [r["x"] for r in records(root / "rows.jsonl") if r["game"] > split], dtype=torch.float32
    )
    states = {}
    predictions = {}
    for k in ("single", "multi"):
        state = torch.load(root / f"{k}.pt", weights_only=True, map_location="cpu")
        model = net()
        model.load_state_dict(state["weights"])
        predictions[k] = model(x).flatten()
        states[k] = state
    count = int((predictions["single"] > states["single"]["threshold"]).sum())
    states["multi"]["threshold"] = threshold(predictions["multi"], count)
    dest.mkdir(parents=True, exist_ok=False)
    for k, s in states.items():
        save(dest / f"{k}.pt", s)
    print(count, states["multi"]["threshold"], flush=True)


if __name__ == "__main__":
    calibrate(*map(Path, sys.argv[1:]))
