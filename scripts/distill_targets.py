"""Score paired branches with and without two full-search replies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.models.policy import encode, load_actor
from junqi.search.repetition import recover
from junqi.training.branches import finish
from junqi.training.storage import append
from scripts.distill_teacher import branch, games, prefix


def guided(game, row):
    v, board = prefix(game, row)
    sims = []
    decisions = []
    if len(row["actions"]) != 2 or len(row["trace"]) != 2:
        raise ValueError("expected two branches")
    for move, trace in zip(row["actions"], row["trace"], strict=True):
        sim = branch(v, board, move)
        if len(trace) > 2:
            raise ValueError("expected up to two replies")
        for i, (fast, search) in enumerate(trace):
            if sim.game.is_terminal() or sim.game.current_player() != 1 - i:
                raise ValueError("unexpected continuation")
            view = sim.decision()
            decisions.append(
                (
                    view,
                    view.actions.index(tuple(fast)),
                    view.actions.index(tuple(search)),
                    i,
                )
            )
            sim.move(tuple(search))
        if len(trace) < 2 and not sim.game.is_terminal():
            raise ValueError("missing teacher reply")
        sims.append(sim)
    return sims, decisions


def init(model):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(model)


@torch.no_grad()
def recover_scores(sims):
    live = [(i, s) for i, s in enumerate(sims) if not s.game.is_terminal()]
    events = [[] for _ in sims]
    while live:
        views = [s.decision() for _, s in live]
        inputs = encode(views, informed=True)
        safe, alerts = recover(views, inputs)
        indices = actor(safe).argmax(1).tolist()
        for idx, depth in alerts:
            v = views[idx]
            events[live[idx][0]].append(
                [len(v.history) + 1, depth, v.actions[indices[idx]]]
            )
        for (_, sim), v, k in zip(live, views, indices, strict=True):
            sim.move(v.actions[k])
        live = [(i, s) for i, s in live if not s.game.is_terminal()]
    scores = [(1 + s.game.get_rewards()[0]) / 2 for s in sims]
    return scores, events


def batch(jobs, *, reopen=False):
    branches = []
    for game, row in jobs:
        sims, _ = guided(game, row)
        branches.extend(sims)
    if reopen:
        scores, events = recover_scores(branches)
    else:
        scores = finish(actor, branches)
    rows = [
        {
            "board": row["board"],
            "game": row["game"],
            "scores": scores[2 * i : 2 * i + 2],
        }
        for i, (_, row) in enumerate(jobs)
    ]

    if reopen:
        for i, row in enumerate(rows):
            row["recovered"] = events[2 * i : 2 * i + 2]
    return rows


def run(model, games_path, traces, out, workers, reopen=False):
    from functools import partial

    if out.exists():
        raise ValueError("expected new output")
    jobs = list(games(games_path, traces))
    blocks = [jobs[i : i + 32] for i in range(0, len(jobs), 32)]
    with ProcessPoolExecutor(workers, initializer=init, initargs=(model,)) as pool:
        for i, results in enumerate(pool.map(partial(batch, reopen=reopen), blocks), 1):
            append(out, results)
            if i % 32 == 0 or i == len(blocks):
                print(i, len(blocks), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "games_path", "traces", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--reopen", action="store_true", help="rescue certified losing fast masks"
    )
    run(**vars(p.parse_args()))
