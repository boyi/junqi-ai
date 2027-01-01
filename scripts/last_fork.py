"""Retest the seventh ply of 165 game 11. Only this move is forced at the fork."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import moves

from junqi.envs.game import reconstruct
from junqi.search import advance140, last_bomb, paired_reserve, pursuit
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from scripts import chase_replay, cost_stress
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged

SOURCES = ((chase_replay.SEED, chase_replay.COUNT), (16631, 24))


def jobs(source):
    data = list(chase_replay.jobs(source))
    _t, i, own, h, old, b = next(job for job in data if job[:2] == (6, -1))
    yield 0, i, own, h, old, b
    for seed, n in SOURCES:
        for k in range(n):
            yield seed, k, own, h, old, None


@torch.no_grad()
def run(job):
    seed, k, own, h, old, board = job
    v = reconstruct(own, 0, 0, h)
    base = games.ev.web.player
    mover = last_bomb.Player(base)
    m = tuple(old)
    offer = last_bomb.propose(base, v, m)
    new = offer.choose(mover.mode)
    if new is None:
        raise ValueError("no intervention")
    if seed:
        worlds = paired_reserve.sample(
            base.actor, base.base.nets, v, seed=seed, count=dict(SOURCES)[seed]
        )
        board = worlds[k]
    result = []
    for player, move in ((base, m), (mover, new)):
        match.verify_choice(
            player, unchanged(v, board, 0, h), None, (move, advance140.State())
        )
        line, score = cost_stress.play(base, board, 0, h, move)
        result.append(
            [score, len(h) + len(line), line[1] if len(line) > 1 else None, line[-1]]
        )
    return {"seed": seed, "k": k, "new": new, "votes": offer.votes, "arms": result}


def other_camp(v, m):
    """Exploratory alternative after observing escapes to G4 on the old sample."""
    check(v)
    if m != (37, 32) or not last_bomb.eligible(v.board, m):
        raise ValueError("different example")
    a = (37, 38)
    g = Guard(v, Evidence(v.history))
    safe = pursuit.screen(v, m, [a])
    if (
        a not in safe
        or a not in g.allowed
        or conceded(g, a)
        or not Defence(v, g).check([a], 3, True)
    ):
        raise ValueError("no safe camp")
    b = after(g.possible, *a)
    if (38, 32) not in moves(b, 0) or (38, 33) not in moves(after(b, 32, 33), 0):
        raise ValueError("lost contact")
    return a


@torch.no_grad()
def other(job):
    seed, k, own, h, old, board = job
    base = games.ev.web.player
    v = reconstruct(own, 0, 0, h)
    m = tuple(old)
    new = other_camp(v, m)
    if seed:
        board = paired_reserve.sample(
            base.actor, base.base.nets, v, seed=seed, count=dict(SOURCES)[seed]
        )[k]
    for args in unchanged(v, board, 0, h):
        if other_camp(reconstruct(*args), m) != new:
            raise ValueError("different decision")
    line, score = cost_stress.play(base, board, 0, h, new)
    return {
        "seed": seed,
        "k": k,
        "new": new,
        "score": score,
        "length": len(h) + len(line),
        "reply": line[1],
        "next_move": line[2],
    }


def compare(path, extra):
    keys = [(0, -1)] + [(s, i) for s, n in SOURCES for i in range(n)]
    totals = {seed: Counter() for seed, _ in SOURCES}
    with path.open() as src, extra.open() as alt:
        for key, a, b in zip(
            keys, map(json.loads, src), map(json.loads, alt), strict=True
        ):
            if (
                key != (a["seed"], a["k"])
                or key != (b["seed"], b["k"])
                or a["new"] != [37, 36]
                or b["new"] != [37, 38]
            ):
                raise ValueError("different forks")
            if not key[0]:
                print("original alternative", b)
                continue
            stats = totals[key[0]]
            root, left = a["arms"]
            right = b["score"]
            stats.update(
                right=right, gain=int(right > root[0]), loss=int(right < root[0])
            )
            for label, reply in (("left", left[2]), ("right", b["reply"])):
                if reply[1] == 32 and reply[2] in (31, 33) and reply[3] == 1:
                    stats[label + ("_g2" if reply[2] == 31 else "_g4")] += 1
                else:
                    stats[label + "_other"] += 1
    for seed, result in totals.items():
        print(seed, dict(result))


def report(path):
    counters = {k: Counter() for k, n in SOURCES}
    keys = [(0, -1)] + [(s, i) for s, n in SOURCES for i in range(n)]
    with path.open() as f:
        first = None
        for key, r in zip(keys, map(json.loads, f), strict=True):
            move = r["new"], r["votes"]
            first = first or move
            if move != first or key != (r["seed"], r["k"]):
                raise ValueError("different root or wrong order")
            if not key[0]:
                print("original", r)
                continue
            old, new = (arm[0] for arm in r["arms"])
            counters[key[0]].update(
                old=old, new=new, gains=int(new > old), losses=int(new < old)
            )
    for seed, result in counters.items():
        print(seed, dict(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--other",
        type=Path,
        help="output for the exploratory H4 fork, after computing H2",
    )
    args = p.parse_args()
    if args.other:
        games.write(args.other, args.workers, other, jobs(args.source))
        compare(args.output, args.other)
    else:
        games.write(args.output, args.workers, run, jobs(args.source))
        report(args.output)
