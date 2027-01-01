"""Compare value calibration at one milestone per game. Output aggregates only."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.models import quiet_outcome as value
from junqi.search.endgame import mobile
from scripts import outcome_games as games
from scripts import paired_reserve_replies as replies


def firsts(own, first, h):
    a, b = Memory(own, 0, first), Memory(own[::-1], 1, 1 - first)
    out = {}
    for e in h[:-1]:
        a.push(e)
        b.push(reverse(e))
        if e[0] or mobile(a.board, 0) > 7:
            continue
        if a.board != b.board[::-1] or a.history != b.history or a.quiet != b.quiet:
            raise ValueError("seat changed inputs")
        for k, eligible in (
            ("seven", True),
            ("two", mobile(a.board, 0) <= 2),
            ("quiet", a.quiet >= 15),
        ):
            if eligible and k not in out:
                out[k] = value.vector(a.board, tuple(a.history), a.quiet)
    return out


def controls(source, part):
    groups = games.GROUPS[part]
    rows = (r for r in games.report.read(source) if r["group"] in groups)
    for key, g in zip(games.report.prev.schedule(groups), rows, strict=True):
        b, f, h = g["board"], g["first"], g["events"]
        if (
            key != (g["group"], g["game"], b, f)
            or games.ev.arena.result(b, f, h) != g["score"]
        ):
            raise ValueError("unexpected game")
        yield private_setup(b, 0), f, h, g["score"]


def run(folder, source, part, volunteers):
    torch.set_num_threads(1)
    if source and part not in ("history", "fresh") or volunteers and part:
        raise ValueError("invalid cohort")
    inputs = (
        controls(source, part)
        if source
        else replies.volunteered(volunteers, scored=True)
    )
    dataset = defaultdict(list)
    count = 0
    for own, f, h, y in inputs:
        count += 1
        for k, x in firsts(own, f, h).items():
            dataset[k].append((x, y))
    print("games", count)
    for classes in (3, 4):
        models = value.restore(folder / f"{classes}.pt")
        for k, rows in dataset.items():
            x, y = zip(*rows, strict=True)
            t = np.eye(3)[(np.asarray(y) * 2).astype(int)]
            p = value.predict(models, x).numpy().astype(float)
            e = (p - t) ** 2
            print(
                classes,
                k,
                len(x),
                "L/D/W",
                t.sum(0),
                "predicted",
                p.sum(0).round(2),
                "draw, all, score errors",
                e[:, 1].mean().round(4),
                e.sum(1).mean().round(4),
                np.mean((p[:, 2] + 0.5 * p[:, 1] - y) ** 2).round(4),
                "draw hits, false",
                int(t[p.argmax(1) == 1, 1].sum()),
                int((1 - t[p.argmax(1) == 1, 1]).sum()),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--source", type=Path)
    kind.add_argument("--volunteers", type=Path)
    parser.add_argument("--part", choices=("history", "fresh"))
    run(**vars(parser.parse_args()))
