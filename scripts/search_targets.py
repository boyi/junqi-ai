"""Freeze an actionable search decision before comparing continuation policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, private_setup, replay
from junqi.models.contest import features
from junqi.models.policy import load_actor
from junqi.search.contest import allowed
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.habits import forecast
from junqi.training.storage import append, records
from scripts.contest_examples import contests
from scripts.posterior_examples import chunks
from scripts.teach_probe import best


def initialize(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)
    if not actor.search.keep_mobile or actor.search.contest is not None:
        raise ValueError("expected the frozen 054H control")


@torch.no_grad()
def proposal(model, v):
    """No board, hidden labels, played action or terminal outcome in this API."""
    candidates = {m: a for m, a in contests(v) if v.board[m[0]] >= 7}
    if not candidates or v.quiet >= 24:
        return
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    if guard.danger or guard.forced:
        return
    scores = probabilities(model, v)
    first = best(v, scores)
    if first not in candidates or scores.count(max(scores)) != 1:
        return
    other = candidates[first]
    if not allowed(v, guard, first, other):
        return
    search = model.search
    q = forecast(search.formation, v, ev, search.habit)
    x, p = features(v, guard, first, other, q)
    return {"moves": [first, other], "rank": v.board[first[0]], "x": x, "p": p}


def select(model, game):
    """First eligible choice per game, independent of the fast continuation."""
    if game["players"] != ["fast", "fast"]:
        raise ValueError("expected fast self-play")
    replay(game)
    board = game["initial"]
    first = game["first"]
    observers = [Memory(private_setup(board, s), s, first) for s in (0, 1)]
    for t, event in enumerate(game["events"]):
        side = first ^ (t % 2)
        v = observers[side].decision()
        result = proposal(model, v)
        if result is not None:
            return dict(
                game=game["game"],
                ply=t,
                side=side,
                first=first,
                initial=board,
                events=game["events"][:t],
                **result,
            )
        for mem in observers:
            mem.push(event)


def batch(games):
    return [row for g in games if (row := select(actor, g)) is not None]


def collect(model, data, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(model,)
    ) as pool:
        for name, allowed_ids in (("valid", [8]), ("train", range(8))):
            src = f"{name}.jsonl"
            jobs = chunks(records(data / src), allowed_ids)
            n = 0
            for i, rows in enumerate(pool.map(batch, jobs), 1):
                append(out / src, rows)
                n += len(rows)
                if i % 16 == 0:
                    print(name, i, n, flush=True)
            print("done", name, n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    collect(**vars(parser.parse_args()))
