"""A separate replay experiment on fixed and abruptly changing opponents."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.army import features, transcript
from junqi.models.formation import distribution
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.habits import Habit
from junqi.search.joint import MINES, SHIELD
from junqi.training.storage import records
from scripts.formation_examples import label, positions


def transition(high, q):
    """Alternative: 5% and 95% shield regimes with a 1/8 switch probability."""
    a = high * (0.95 * 3 * q + 0.05 * (1 - q))
    b = (1 - high) * (0.05 * 3 * q + 0.95 * (1 - q))
    return 0.125 + 0.75 * a / (a + b)


def observations(net, row, side):
    own = private_setup(row["initial"], side)
    memory = Memory(own, side, row["first"])
    data = []
    for _, v, ev, _, targets in positions(memory, row["events"]):
        q = distribution(net, v, ev, encode=features)
        cells = sorted(targets)
        data.append((q, cells))
    end = transcript(own, side, row["first"], row["events"])
    q = distribution(net, end, Evidence(end.history), encode=features)
    return data, round(float(q @ SHIELD.double()), 6)


def predict(data, priors):
    odds = torch.tensor([3 * p / (1 - p) for p in priors], dtype=torch.double)
    weights = 1 + (odds[:, None] - 1) * SHIELD
    result = []
    for q, cells in data:
        p = q * weights
        p /= p.sum(1, keepdim=True)
        result.append((p @ MINES.double())[:, cells].T)
    return result


def replay_series(net, boards):
    if len(boards) != 8 or len({tuple(block[0]["initial"]) for block in boards}) != 8:
        raise ValueError("expected eight distinct boards")
    for who in ("new", "old"):
        for lane in range(4):
            habit, high, latest = Habit(), 0.5, 0.5
            for j, block in enumerate(boards):
                r = block[lane ^ (j % 4)]
                replay(r)
                side = r["players"].index(who)
                priors = [0.5, habit.rate, 0.05 + 0.9 * high, latest]
                data, q = observations(net, r, side)
                estimates = predict(data, priors)
                habit = habit.update(q)
                high = transition(high, q)
                latest = 0.05 + 0.9 * (3 * q / (1 + 2 * q))
                # Attach withheld labels only to score the frozen forecasts.
                truth = label(r["initial"], side)
                errors = torch.zeros(len(priors), dtype=torch.double)
                count = 0
                for (_, cells), p in zip(data, estimates, strict=True):
                    errors += ((p - MINES[truth, cells, None]) ** 2).sum(0)
                    count += len(cells)
                yield {
                    "turn": j,
                    "lane": lane,
                    "who": who,
                    "prior": priors,
                    "mass": q,
                    "n": count,
                    "errors": errors.tolist(),
                }


def tracks(folder):
    """Use every board once per schedule. The two schedules are paired."""
    for index in range(2):
        for a, b in (("web", "scatter"), ("six", "free")):
            blocks = {}
            for name in (a, b):
                rows = list(records(folder / name / f"{index:03}.jsonl"))
                if len(rows) != 32:
                    raise ValueError("incomplete archive")
                blocks[name] = [rows[i : i + 4] for i in range(0, 32, 4)]
                if any(
                    len({tuple(x["initial"]) for x in block}) != 1
                    for block in blocks[name]
                ):
                    raise ValueError("different boards in a color swap")
            for before, after in ((a, b), (b, a)):
                for tail in (before, after):
                    yield index, before, tail, blocks[before][:4] + blocks[tail][4:]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    net = load_actor(args.model).search.formation
    for i, start, tail, boards in tracks(args.folder):
        for row in replay_series(net, boards):
            print(json.dumps({"index": i, "start": start, "tail": tail, **row}))
