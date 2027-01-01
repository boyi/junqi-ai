"""Reconstruct pre-fork plans only from own setup and public events, then swap armies."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import paired_reserve
from scripts import rank_games as games
from scripts.branch_audit import unchanged
from scripts.replan_eval import summary


def pending(player, own, f, h):
    state = None
    for t, e in enumerate(h):
        if not e[0]:
            move, state = player.step(own, 0, f, h[:t], state)
            if tuple(e[1:3]) != move:
                raise ValueError("earlier deviation")
    return state


def decision(player, args, state):
    raw, post = player.step(*args, state)
    return rotate(raw, args[1]), post


def compare(own, f, h, *, resume=True):
    """No archive key, observed move at the fork, score or opponent ranks."""
    base, trial = games.ev.web.player, games.candidate
    actors = (base, trial)
    plans = [pending(p, own, f, h) if resume else None for p in actors]
    v = reconstruct(own, 0, f, h)

    def pick(args):
        return [decision(p, args, z) for p, z in zip(actors, plans, strict=True)]

    first = pick((own, 0, f, h))
    arms = paired_reserve.sample(base.actor, base.base.nets, v)
    for b in arms:
        for args in unchanged(v, b, f, h):
            if pick(args) != first:
                raise ValueError("changed decision or pending plan")
    return first, len(set(map(tuple, arms)))


def checked(source, alternative):
    jobs = games.controls.archive.prev.schedule(games.controls.FRESH)
    with source.open() as a, alternative.open() as b:
        for job, g, r in zip(jobs, map(json.loads, a), map(json.loads, b), strict=True):
            group, n, army, f = job
            if army != g["board"]:
                raise ValueError("wrong opening")
            for side in (g, r):
                if (group, n, f) != (
                    side["group"],
                    side["game"],
                    side["first"],
                ) or games.ev.arena.result(army, f, side["events"]) != side["score"]:
                    raise ValueError("wrong schedule or result")
            yield g, r


@torch.no_grad()
def audit(pair):
    g, r = pair
    old, new = g["events"], r["events"]
    if old == new:
        return None
    t = next(i for i, (x, y) in enumerate(zip(old, new)) if x != y)
    if old[t][0] or new[t][0]:
        raise ValueError("opponent changed first")
    arms, distinct = compare(private_setup(g["board"], 0), g["first"], old[:t])
    moves = [list(m) for m, _ in arms]
    if moves != [old[t][1:3], new[t][1:3]]:
        raise ValueError("unreproducible fork")
    return {
        "game": g["game"],
        "at": t,
        "moves": moves,
        "unique": distinct,
        "contact": [old[t][3], new[t][3]],
        "scores": [g["score"], r["score"]],
    }


def run(source, alternative, weights, mode, workers):
    pairs = list(checked(source, alternative))
    with ProcessPoolExecutor(
        workers, initializer=games.setup, initargs=(weights, mode)
    ) as pool:
        changes = []
        for result in pool.map(audit, pairs):
            if result:
                changes.append(result)
                print(json.dumps(result), flush=True)
    a, b = ([pair[i]["score"] for pair in pairs] for i in range(2))
    for scores in (a, b):
        print("wdl", [scores.count(k) for k in (1, 0.5, 0)])
    print("changed", len(changes), summary(b, a, 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "alternative", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument("--mode", choices=games.monotone.MODES, default="net")
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
