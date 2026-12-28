"""Teach a paired probe with the actual opponent reply and the next own search."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import neural_prior
from junqi.training.branches import finish
from junqi.training.storage import append, records
from scripts import probe_train
from scripts.check_draws import choose


def best(v, scores):
    return v.actions[scores.index(max(scores))]


@torch.no_grad()
def teacher(actor, v):
    """See only the current player's decision, never the referee's formation."""
    prior = neural_prior(actor, v)
    fast = best(v, prior)
    return fast, best(v, actor.search.refine(actor, v, prior))


def guide(actor, sim, target):
    """Move in the searcher's own orientation on both turns."""
    trace = []
    for side in (1, 0):
        if sim.game.is_terminal():
            break
        if sim.game.current_player() != side:
            raise ValueError("expected opponent then own turn")
        v = sim.decision()
        fast, move = teacher(actor, v)
        record = {"fast": fast, "search": move}
        if not side:
            engineers = {m for m in v.actions if m[1] == target and v.board[m[0]] == 1}
            record.update(
                available=bool(engineers),
                fast_clear=fast in engineers,
                search_clear=move in engineers,
            )
        trace.append(record)
        sim.move(move)
    return trace


def complete(actor, sim):
    while not sim.game.is_terminal():
        sim.move(choose(actor, sim.decision()))
    return (1 + sim.game.get_rewards()[0]) / 2


def batch(job):
    seed, games, full = job
    actor = probe_train.actor
    rows, probes, controls = [], [], []
    for i, rec in enumerate(games):
        pair = probe_train.candidate(rec, Random(seed + i))
        if not pair:
            continue
        row, sims = pair
        if full:
            # Run the same prefix and first two decisions, then use full search to terminal.
            row["trace"] = [guide(actor, s, row["move"][1]) for s in sims]
            row["score"] = [complete(actor, s) for s in sims]
        else:
            control, copies = probe_train.candidate(rec, Random(seed + i))
            if row != control:
                raise ValueError("mismatched control")
            controls.extend(copies)
            row["trace"] = [guide(actor, s, row["move"][1]) for s in sims]
            probes.extend(sims)
        rows.append(row)
    if not full:
        for name, sims in (("score", probes), ("quick", controls)):
            scores = finish(actor, sims)
            for i, row in enumerate(rows):
                row[name] = scores[4 * i : 4 * i + 4]
    return rows


def run(model, games, out, workers, seed, limit, full):
    if out.exists() or limit < 1:
        raise ValueError("expected new output and a positive game count")
    data = list(records(games))[:limit]
    if not data:
        raise ValueError("no games")
    width = 4 if full else 32
    jobs = [(seed + i, data[i : i + width], full) for i in range(0, len(data), width)]
    n = 0
    with ProcessPoolExecutor(
        workers, initializer=probe_train.init, initargs=(model,)
    ) as pool:
        for i, rows in enumerate(pool.map(batch, jobs), 1):
            append(out, rows)
            n += len(rows)
            if not i % 4 or i == len(jobs):
                print(i, len(jobs), n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "games", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=49141)
    p.add_argument("--limit", type=int, required=True)
    p.add_argument("--full", action="store_true")
    run(**vars(p.parse_args()))
