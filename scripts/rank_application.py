"""Does the first pairwise switch survive the rest of deployment? Change this turn only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import horizon
from scripts import rank_audit, rank_games, rank_isolate, rank_mine
from scripts.rank_late import load, pick

ev = rank_games.ev


@torch.no_grad()
def compare(item):
    g, r, skip = item
    b, f, t = g["board"], g["first"], r["at"]
    h = g["events"][:t]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h)
    old = ev.web.player
    pair = rank_mine.select(old.actor, v, rank_mine.context(old.actor, v))
    if (
        not pair
        or not pair["natural"]
        or json.loads(json.dumps(pair)) != {k: r[k] for k in pair}
    ):
        raise ValueError("different initial comparison")
    plan = rank_audit.pending(old, own, f, h)
    original = horizon.reconsider

    def check(actor, view, e, guard, pred, other, dist, alternative):
        if skip and actor is rank_games.candidate.actor and view == v:
            return dist
        return original(actor, view, e, guard, pred, other, dist, alternative)

    # Single-threaded worker. The old policy and all later plies are intact.
    with patch.object(horizon, "reconsider", check):
        return continuation(g, r, pair, plan, v, own)


def continuation(g, r, pair, plan, v, own):
    b, f, t = g["board"], g["first"], r["at"]
    h = g["events"][:t]
    old = ev.web.player
    answers = []
    for player in (old, rank_games.candidate):
        dist = rank_mine.probabilities(player.actor, v)
        raw, post = player.step(own, 0, f, h, plan)
        answers.append((v.actions[dist.index(max(dist))], raw, post))
    (a, m, z), (c, n, state) = answers
    if list(m) != g["events"][t][1:3]:
        raise ValueError("old plan mismatch")
    y = g["score"]
    if (m, z) != (n, state):
        p = rank_isolate.Insert(t, plan)
        line, y = ev.arena.play(p, b, f, 0, prefix=h)
        if (
            ev.arena.play(p, b, f, 1, prefix=h) != (line, y)
            or ev.arena.result(b, f, line) != y
            or line[t][1:3] != list(n)
        ):
            raise ValueError("continuation mismatch")
    return {
        "group": g["group"],
        "game": g["game"],
        "at": t,
        "pair": pair["actions"],
        "search": [a, c],
        "moves": [m, n],
        "scores": [g["score"], y],
    }


def run(weights, pairs, paths, workers, skip):
    data = {(g["group"], g["game"]): g for g in rank_mine.source(paths, "past")}
    w = json.loads(weights.read_text())
    tasks = [
        (data[r["group"], r["game"]], r, skip)
        for r in load(pairs, rank_mine.controls.PREVIOUS)
        if r["side"] == 0 and r["natural"] and pick(r, w["ridge"]) != pick(r, w["net"])
    ]
    print("replay", len(tasks), flush=True)
    with ProcessPoolExecutor(
        workers, initializer=rank_games.setup, initargs=(weights, "net")
    ) as pool:
        for r in pool.map(compare, tasks):
            print(json.dumps(r), flush=True)
    print("done", len(tasks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("pairs", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--skip",
        action="store_true",
        help="bypass only the candidate root horizon check",
    )
    run(**vars(p.parse_args()))
