"""Collect both continuations for the masked decision. No selection by score."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import repeat
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from junqi.search import relief
from scripts import relief_pairs as fast
from scripts import rival_eval as trial

ev = trial.ev


def replay(b, f, accept):
    player = relief.Player(ev.web.player, trial.model, accept)
    h, y = ev.arena.play(player, b, f, 0)
    if ev.arena.play(player, b, f, 1) != (h, y) or ev.arena.result(b, f, h) != y:
        raise ValueError("mismatched continuation")
    return h, y


@torch.no_grad()
def compare(job):
    (split, r), previous = job
    b, f, h, y = r["board"], r["first"], r["events"], r["score"]
    row = {"group": r["group"], "game": r["game"], "split": split, "base": y}
    if ev.arena.result(b, f, h) != y or (
        previous is not None and any(previous[k] != v for k, v in row.items())
    ):
        raise ValueError("invalid control")
    own = private_setup(b, 0)
    hit = fast.find(own, f, h)
    if not hit:
        return row
    t, q = hit
    # Prior paired replays are optional. Reuse only a confirmed identical first
    # fork of the frozen 147 policy with the same move and no later proposals.
    if previous and previous.get("at") == t:
        if (
            trial.find(ev.web.player.actor, trial.model, own, f, h) != hit
            or json.loads(json.dumps(asdict(q))) != previous["screen"]
        ):
            raise ValueError("different fork")
        line = h[:t] + previous["suffix"]
        score = previous["score"]
        row["reused"] = True
    else:
        line, score = replay(b, f, lambda *_: True)
        if line == h:
            row["pending"] = True
            return row
    if (
        line[:t] != h[:t]
        or tuple(line[t][1:3]) != q.move
        or ev.arena.result(b, f, line) != score
    ):
        raise ValueError("wrong divergence")
    row.update(at=t, offer=asdict(q), score=score, suffix=line[t:])
    return row


def run(folder, source, output, parts, workers, previous):
    records = trial.data.records(source, parts)
    if previous:
        old = map(json.loads, previous.read_text().splitlines())
        jobs = zip(records, old, strict=True)
    else:
        jobs = zip(records, repeat(None))
    count = reused = 0
    with (
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=trial.setup, initargs=(folder,)
        ) as pool,
    ):
        for n, row in enumerate(pool.map(compare, jobs), 1):
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            count += int("at" in row)
            reused += int("reused" in row)
            if n % 32 == 0:
                print("games, branches, reused", n, count, reused, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "source", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(trial.data.SPLITS))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--previous", type=Path)
    run(**vars(p.parse_args()))
