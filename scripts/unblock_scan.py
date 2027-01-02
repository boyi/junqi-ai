"""Find first potential exits, reusing checked 181 controls from the same schedule."""

import argparse
import json
from itertools import chain
from pathlib import Path

from junqi.envs.game import Memory, private_setup
from junqi.search import mine_guard, unblock
from scripts import mine_guard_profile as profile
from scripts import mine_guard_rival as rival
from scripts import mine_guard_trial as previous
from scripts import price_rows
from scripts import reexposure_games as games
from scripts.return_eval import SCHEDULE


def keys(split):
    if split == "past":
        yield from profile.keys("past")
        yield from profile.keys("fresh")
        return
    if split == "rival":
        groups = price_rows.HISTORY + price_rows.TEST + ("159", "160", "161", "162")
    elif split == "fresh":
        groups = games.UNBLOCK
    else:
        raise ValueError("unknown split")
    for group in groups:
        for i in range(4 * SCHEDULE[group][1]):
            yield [group, i + 1, 0, i % 2]


def validate(rows, split):
    if [r["key"] for r in rows] != list(keys(split)):
        raise ValueError("incomplete or misaligned games")
    for row in rows:
        if "game" in row:
            g = row["game"]
            if (
                profile.key(g) != row["key"]
                or row["base"] != g["score"]
                or not row["opportunities"]
            ):
                raise ValueError("different screened game")
        elif "opportunities" in row:
            raise ValueError("missing screened game")


def source(split, paths, controls):
    if split == "fresh":
        if len(paths) != 1 or controls:
            raise ValueError("expected one new 181 schedule")
        for g in games.stream(paths[0]):
            if g["group"] != "182":
                raise ValueError("wrong held-out layout")
            yield dict(g, side=0, proof=False)
        return
    if split == "past":
        if len(controls) != 2:
            raise ValueError("missing 181 results")
        jobs = chain(
            previous.roles(paths[:-1], "past"), previous.roles(paths[-1:], "fresh")
        )
        rows = chain(
            profile.read(controls[0], "past"), profile.read(controls[1], "fresh")
        )
    else:
        if split != "rival" or len(controls) != 1:
            raise ValueError("expected 181 versus 061")
        jobs = (dict(g, side=0) for g in rival.source(paths))
        rows = map(json.loads, controls[0].read_text().splitlines())
    for g, row in zip(jobs, rows, strict=True):
        if profile.key(g) != row["key"] or g["score"] != row["ref"]:
            raise ValueError("inconsistent game key or reference")
        line = g["events"]
        proof = bool(row.get("proof"))
        if "ply" in row:
            k = row["ply"]
            if line[k][1:3] != row["old"] or row["new"] != row["suffix"][0][1:3]:
                raise ValueError("different intervention")
            line = line[:k] + row["suffix"]
            proof = False
        # A retained winning proof can only suppress later exits. Its prefix
        # equals 140 until the first proof and no later decision may deviate.
        if proof:
            if row["score"] != 1:
                raise ValueError("unsuccessful proof")
        elif games.ev.arena.result(g["board"], g["first"], line) != row["score"]:
            raise ValueError("wrong result")
        yield dict(g, events=line, score=row["score"], proof=proof)


def screen(g):
    h = g["events"]
    mem = Memory(private_setup(g["board"], 0), 0, g["first"])
    opportunities = []
    for k, e in enumerate(h):
        old = tuple(e[1:3])
        if (
            k
            and not e[0]
            and not e[3]
            and mine_guard.exposed(mem.board, old, mem.quiet, h[k - 1][2])
            and unblock.choices(mem.decision(), old)
        ):
            opportunities.append(k)
        mem.push(e)
    result = {"key": profile.key(g), "base": g["score"]}
    if opportunities:
        result.update(game=g, opportunities=opportunities)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["past", "rival", "fresh"])
    p.add_argument("output", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--controls", nargs="+", type=Path, default=[])
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, screen, source(a.split, a.paths, a.controls))
    with a.output.open() as src:
        rows = list(map(json.loads, src))
    validate(rows, a.split)
    print(
        len(rows),
        "starts",
        sum("game" in r for r in rows),
        "screened",
        sum(len(r.get("opportunities", ())) for r in rows),
        "positions",
    )
