"""Compare matched probe learners against 039, sharing only identical masked views."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from pathlib import Path
from random import Random

import torch
from junqi._engine import Game

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.probe import weights
from junqi.search.tree import Search
from junqi.training.games import Table
from junqi.training.storage import append
from scripts.safe_pairs import openings
from scripts.scale_eval import metrics
from scripts.teach_probe import best

ARMS = ("reply", "quick", "prior")
GROUPS = ("six", "web", "scatter")


class Shared(Search):
    """Share the frozen search. Each arm rechecks past defence with its own policy."""

    def __init__(self, path, models):
        super().__init__(torch.load(path, map_location="cpu", weights_only=True))
        if (
            self.counter != 1
            or self.probe
            or self.extend
            or self.field
            or self.joint is not None
        ):
            raise ValueError("expected base 039")
        self.actor = load_actor(path)
        self.variants = {"old": self.actor.search}
        for name in ARMS:
            variant = copy(self.actor.search)
            variant.probe = weights(json.loads(models[name].read_text())["weights"])
            variant.extend = True
            self.variants[name] = variant

    def _finalize(self, *args):
        return {
            name: variant._finalize(*args) for name, variant in self.variants.items()
        }

    @torch.no_grad()
    def distributions(self, v):
        return self.refine(self.actor, v, neural_prior(self.actor, v))

    def pick(self, v):
        return {name: best(v, p) for name, p in self.distributions(v).items()}


def init(path, models):
    global shared
    torch.set_num_threads(1)
    shared = Shared(path, models)


def play_board(index, board, first, decide):
    # The key includes the entire public transcript and the current player's own ranks.
    pick = lru_cache(maxsize=2048)(decide)
    for side in (0, 1):
        for name in ARMS:
            t = Table(
                index * 4 + side * 2 + first + 1,
                board.copy(),
                first,
                ("new", "old")[:: 1 - 2 * side],
            )
            game = Game(board, first)
            memories = [Memory(private_setup(board, p), p, first) for p in (0, 1)]
            while not game.is_terminal():
                p = game.current_player()
                v = memories[p].decision()
                move = pick(v)[name if p == side else "old"]
                event = game.step(rotate(move, p))
                t.events.append(event)
                for mem in memories:
                    mem.push(event)
            t.result = game.result()
            yield name, t
    pick.cache_clear()


def batch(job):
    group, index, seed, out = job
    scores = {}
    tables = {k: [] for k in ARMS}
    rng = Random(seed + index)
    for i, board in enumerate(openings(rng, index, group == "web", group == "scatter")):
        for first in (0, 1):
            for name, t in play_board(i, board, first, shared.pick):
                tables[name].append(t)
    for name, games in tables.items():
        games.sort(key=lambda t: t.game)
        rows = [t.record() for t in games]
        for row in rows:
            replay(row)
        append(out / f"{name}-{group}" / f"{index:03}.jsonl", rows)
        scores[name] = [
            0.5 if t.result[0] == 2 else int(t.players[t.result[0]] == "new")
            for t in games
        ]
    return group, index, scores


def summary(scores, seed):
    result = {
        k: dict(metrics(s, seed), win=s.count(1), draw=s.count(0.5), loss=s.count(0))
        for k, s in scores.items()
    }
    for name in ("quick", "prior"):
        deltas = [a - b for a, b in zip(scores["reply"], scores[name], strict=True)]
        result[f"reply-{name}"] = dict(
            metrics(deltas, seed), changed=sum(d != 0 for d in deltas)
        )
    return result


def run(base, out, models, workers, seed, blocks):
    if not 1 <= blocks <= 1000:
        raise ValueError("expected 1 to 1000 blocks per opening family")
    jobs = []
    for i, group in enumerate(GROUPS):
        for arm in ARMS:
            (out / f"{arm}-{group}").mkdir(parents=True)
        jobs.extend((group, j, seed + 1000 * i, out) for j in range(blocks))
    results = {g: {name: [] for name in ARMS} for g in (*GROUPS, "all")}
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(base, models)
    ) as pool:
        for group, index, scores in pool.map(batch, jobs):
            for name in ARMS:
                for g in (group, "all"):
                    results[g][name].extend(scores[name])
            print(group, index, flush=True)
    print(json.dumps({g: summary(scores, seed) for g, scores in results.items()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    for name in ARMS:
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=492810)
    p.add_argument("--blocks", type=int, default=12)
    args = vars(p.parse_args())
    run(models={k: args.pop(k) for k in ARMS}, **args)
