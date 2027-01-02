"""Recheck a probe in the original match, against 184, from both seats."""

import argparse
import json
from functools import partial
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.models import headquarters as hq
from junqi.search import before_probe as plan
from scripts import flag_location_rows as data
from scripts import mine_guard_rival, save_trial

games = data.games
CONTROL = ("182", "184", "184b")


def load():
    obj = json.loads(Path("configs/location186.json").read_text())
    if tuple(obj["train"]) != data.TRAIN:
        raise ValueError("different training batches")
    return hq.Model(tuple(obj["weights"]))


def screen(g, model):
    for _, v, m in data.probe(g):
        return plan.propose(games.ev.web.player.actor, model, v, m) is not None
    return False


def source(paths, changes, previous):
    if changes:
        (path,) = paths
        yield from save_trial.controls(path, changes, previous)
    else:
        if previous is not None:
            raise ValueError("missing changes")
        for g in save_trial.archive(paths):
            if g["group"] not in data.HOLD:
                raise ValueError("expected held-out controls")
            yield g


def run(g, *, model):
    b, f = g["board"], g["first"]
    other = mine_guard_rival.Rival() if g["group"] == "182" else games.ev.web.player
    h, y, *_ = games.verified(b, f, lambda: (save_trial.incumbent(), other))
    if g["group"] in CONTROL and (h, y) != (g["events"], g["score"]):
        raise ValueError("changed control")
    line, z, *_ = games.verified(
        b, f, lambda: (plan.Player(save_trial.incumbent(), model, wide=True), other)
    )
    key = [g["group"], g["game"], g["side"]]
    row = {"key": key, "base": y, "score": z}
    if h == line:
        return row
    t = next(i for i, (a, c) in enumerate(zip(h, line)) if a != c)
    old, new = tuple(h[t][1:3]), tuple(line[t][1:3])
    v = reconstruct(private_setup(b, 0), 0, f, h[:t])
    if h[t][0] or plan.propose(games.ev.web.player.actor, model, v, old) != new:
        raise ValueError("incorrect divergence")
    hit = b[old[1]] == -12
    if hit and (y != 1 or z != 1 or len(line) > t + 3):
        raise ValueError("missed immediate win")
    return dict(
        row,
        ply=t,
        old=old,
        new=new,
        hit=hit,
        prefix=h[:t],
        original=h[t:],
        suffix=line[t:],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--changes", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    games.ev.web.setup()
    model = load()
    selected = [
        g for g in source(args.paths, args.changes, args.previous) if screen(g, model)
    ]
    games.write(args.output, args.workers, partial(run, model=model), selected)
    with args.output.open() as stream:
        rows = list(map(json.loads, stream))
    print("selected", len(rows), "changed", sum("ply" in x for x in rows))
    print("points", sum(x["base"] for x in rows), sum(x["score"] for x in rows))
