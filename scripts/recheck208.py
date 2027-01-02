"""Post-hoc only. The other three-round defence in new opening 20, ply 73."""

import argparse
from pathlib import Path

from junqi._engine import coverage_status

from junqi.models.flag_signal import draws
from junqi.search import sample208 as p
from junqi.search.evidence import Evidence
from scripts import archive204, scan208
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix

PLY = 73
ORIGINAL = (33, 32)
TAKE = (19, 53)
COVER = (46, 52)


def options(v):
    p.check(v)
    masks = p.Defence(v).masks
    return tuple(
        m
        for m in v.actions
        if coverage_status(v.board, masks, v.quiet, m, 3, 100000) is True
    )


def jobs(path):
    _, b, f, h, _ = next(
        job for job in scan208.source(path, False) if job[0] == (20, 0, 0)
    )
    v = next(v for k, v, m in archive204.decisions(b, f, h) if k == PLY - 1)
    prefix = h[: PLY - 1]
    if set(options(v)) != {TAKE, COVER} or tuple(h[PLY - 1][1:3]) != ORIGINAL:
        raise ValueError("different problem")
    yield 0, b, f, prefix
    live = tuple(Evidence(v.history).at.values())
    seen = {tuple(b[i] for i in live)}
    for army in draws(v, 64, 208073):
        profile = tuple(army[i] for i in live)
        if profile in seen:
            continue
        if len(list(unchanged(v, army, f, prefix))) != 2:
            raise ValueError("missing view")
        yield len(seen), army, f, prefix
        seen.add(profile)
        if len(seen) == 9:
            return
    raise ValueError("missing distinct assignments")


class Force:
    def __init__(self, move):
        self.move = move

    def step(self, own, seat, first, h, state):
        args = own, seat, first, h
        move, post = player().step(*args, state)
        if len(h) != PLY - 1:
            return move, post
        if (
            p.rotate(move, seat) != ORIGINAL
            or not p.free(state)
            or not isinstance(post, p.State)
            or not p.free(post)
        ):
            raise ValueError("not a free decision")
        v = p.reconstruct(*args)
        return p.rotate(self.move, seat), p.mine_guard.Pending(post, v, self.move, 2)


def run(job):
    index, b, f, prefix = job
    result = {"draw": index}
    for name, move in (("take", TAKE), ("cover", COVER)):

        def make(move=move):
            if index == 0:
                return Force(move), player()
            return Prefix(Force(move), prefix, 0), Prefix(player(), prefix, 1)

        h, y, *_ = games.verified(b, f, make)
        if h[: PLY - 1] != prefix or tuple(h[PLY - 1][1:3]) != move:
            raise ValueError("incorrect branch")
        result[name] = {"score": y, "end": ending(b, f, h), "tail": h[PLY - 1 :]}
        print(index, name, y, len(h), result[name]["end"], flush=True)
    return result


if __name__ == "__main__":
    t = argparse.ArgumentParser()
    t.add_argument("source", type=Path)
    t.add_argument("out", type=Path)
    t.add_argument("--workers", type=int, default=2)
    a = t.parse_args()
    games.write(a.out, a.workers, run, list(jobs(a.source)))
