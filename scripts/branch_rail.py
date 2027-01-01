"""Enumerate the defender's replies after the attack in 138 game 99."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts.branch_pairs import ev

ENGINEER = (32, 6)


def position(raw, archive, source):
    job = next(job for job in ev.data.jobs([("138", raw, archive)], []) if job[1] == 99)
    _, _, r, arc = job
    h, y = ev.baseline(r, arc)
    b, first = r["board"], r["first"]
    with source.open() as f:
        row = next(
            z for z in map(json.loads, f) if (z["group"], z["game"]) == ("138", 99)
        )
    if (
        row["at"] != 36
        or y != row["base"]
        or h[36:] != row["control"]
        or row["suffix"][0][:4] != [0, 8, 6, 2]
    ):
        raise ValueError("not the expected fork")
    return b, first, h[:36], row


def after(b, first, h, m):
    ref = Game(b, first)
    for e in h:
        if ref.step(tuple(e[1:3])) != e:
            raise ValueError("invalid prefix")
    return [*h, ref.step(m)]


def compare(job):
    b, first, h, answer = job
    prefix = after(b, first, h, answer)
    v = reconstruct(private_setup(b, 0), 0, first, prefix)
    a = ev.web.player
    line, y = ev.arena.play(a, b, first, 0, prefix=prefix)
    if (
        ev.arena.play(a, b, first, 1, prefix=prefix) != (line, y)
        or ev.arena.result(b, first, line) != y
        or line[: len(prefix)] != prefix
    ):
        raise ValueError("continuation changed across seats")
    return {
        "reply": answer,
        "open": ENGINEER in v.actions,
        "played": tuple(line[len(prefix)][1:3]) == ENGINEER,
        "score": y,
        "suffix": line[len(h) :],
    }


def run(raw, archive, source, output, workers):
    b, first, h, row = position(raw, archive, source)
    prefix = after(b, first, h, (8, 6))
    if prefix[-1] != row["suffix"][0]:
        raise ValueError("wrong sacrifice")
    defender = reconstruct(private_setup(b, 1), 1, first, prefix)
    jobs = [(b, first, prefix, rotate(m, 1)) for m in defender.actions]
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for result in pool.map(compare, jobs):
            if list(result["reply"]) == row["suffix"][1][1:3] and (
                result["suffix"] != row["suffix"][1:] or result["score"] != row["score"]
            ):
                raise ValueError("could not reproduce original response")
            print(json.dumps(result, separators=(",", ":")), file=f, flush=True)
            print(
                result["reply"],
                result["open"],
                result["played"],
                result["score"],
                len(result["suffix"]),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw")
    p.add_argument("archive")
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
