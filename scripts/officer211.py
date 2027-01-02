"""A counterfactual stress test of three commander moves. Do not estimate frequencies."""

import argparse
import json
from pathlib import Path
from random import Random

from junqi.search.evidence import Evidence
from junqi.search.sampling import Sampler, opening
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix
from scripts.worlds208 import example

CASES = Path(__file__).resolve().parents[1] / "tests/exchange211.json"
COLUMNS = {"H1": 35, "G2": 31, "G3": 32}


def pairs():
    case = json.loads(CASES.read_text())["commander"]
    v, (i, j), f, h = example(case)
    if len(h) != 38 or (i, j) != (36, 35) or v.board[i] != 9:
        raise ValueError("wrong tactical position")
    ev = Evidence(v.history, stable_sampling=True)
    token = ev.at[j]
    sampler = Sampler(ev, [[1] * 12] * 25)
    rng = Random(21139)
    for rank in range(1, 8):
        # Change just H1 and the immobile non-flag HQ occupant, preserving stock,
        # the flag, and every other mobile piece within each pair.
        flag = 1 if rank % 2 else 3
        hq = 4 - flag
        fixed = {token: rank, hq: 10, flag: 12}
        roles = sampler.draw(rng, fixed=fixed)
        board = opening(v)
        for x, r in roles.items():
            board[x] = -r
        for bomb in (False, True):
            b = board.copy()
            if bomb:
                b[token], b[hq] = b[hq], b[token]
            if len(list(unchanged(v, b, f, h))) != 2:
                raise ValueError("different evidence")
            yield rank, bomb, b, f, h


def run(job):
    rank, bomb, b, f, h = job
    out = {"rank": rank, "bomb": bomb}
    for label, target in COLUMNS.items():
        # Prefix uses only the player and the move. The referee computes all
        # combat and reveals. Neither player inherits a continuation after it.
        def make(target=target):
            return Prefix(player(), [*h, [0, 36, target]], 0), Prefix(player(), h, 1)

        line, y, *_ = games.verified(b, f, make)
        if line[: len(h)] != h or line[len(h)][1:3] != [36, target]:
            raise ValueError("different opening or branch")
        out[label] = {"score": y, "tail": line[len(h) :], "end": ending(b, f, line)}
    print(rank, bomb, *[out[n]["score"] for n in COLUMNS], flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    games.write(args.out, args.workers, run, list(pairs()))
