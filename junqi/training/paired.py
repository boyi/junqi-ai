"""Generate terminal comparisons on independent, compatible training armies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, bucket, private_setup
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired import shortlist
from junqi.search.sampling import Sampler, opening
from junqi.search.strata import intruder
from junqi.search.tree import Simulation
from junqi.training.branches import check_game, finish
from junqi.training.storage import append, records


def worlds(v, e, rows, rng, count):
    """Skip held-out or duplicate formations, including when few ranks remain."""
    own = opening(v)
    sampler = Sampler(e, rows)
    seen = set()
    for _ in range(8 * count):
        b = own.copy()
        for t, r in sampler.draw(rng).items():
            b[t] = -r
        enemy = tuple(-x for x in b[:30][::-1])
        if enemy in seen or bucket(list(enemy)) >= 8:
            continue
        seen.add(enemy)
        yield b
        if len(seen) == count:
            return


def branches(v, actions, boards):
    """Keep the enemy setup fixed within every pair. It never enters the actor."""
    sims = []
    for board in boards:
        for move in actions:
            sim = Simulation(board, v.history)
            if sim.decision() != v:
                raise ValueError("hypothetical board changed the observation")
            sim.move(move)
            sims.append(sim)
    return sims


def proposal(actor, v, count, rng):
    e = Evidence(v.history)
    g = Guard(v, e)
    if g.danger or g.forced or len(g.allowed) < 2:
        return
    choices = shortlist(v, probabilities(actor, v), g)
    if not choices:
        return
    rows = actor.search.distribution(e, v.history).tolist()
    boards = list(worlds(v, e, rows, rng, count))
    if len(boards) != count:
        return
    actions, prior = zip(*choices, strict=True)
    return dict(actions=actions, prior=prior), branches(v, actions, boards)


def select(actor, rec, count, seed):
    check_game(rec)
    rng = Random(seed)
    # Skip a random number of early opportunities to vary the game phase.
    skip = rng.randrange(5)
    mem = [Memory(private_setup(rec["initial"], p), p, rec["first"]) for p in (0, 1)]
    for k, event in enumerate(rec["events"]):
        v = mem[event[0]].decision()
        if v.quiet < 24 and intruder(v, {x for x, r in enumerate(v.board) if r < 0}) is not None:
            if skip:
                skip -= 1
            else:
                result = proposal(actor, v, count, rng)
                if result:
                    row, sims = result
                    row.update(game=rec["game"], ply=k)
                    return row, sims
        for m in mem:
            m.push(event)


def initialize(base):
    global model
    torch.set_num_threads(1)
    model = load_actor(base)
    s = model.search
    if not (s.raid and s.contain and s.coverage and s.joint is None
            and not s.stratify and s.paired is None):
        raise ValueError("expected the frozen 016 policy")


def batch(job):
    source, games, count, seed = job
    pending, sims = [], []
    for rec in games:
        result = select(model, rec, count, seed + rec["game"])
        if result:
            row, branches_ = result
            pending.append(dict(row, source=source))
            sims.extend(branches_)
    # Only the frozen, masked actor continues. Do not run a full tree at
    # every continuation ply or reuse any recorded continuation.
    scores = iter(finish(model, sims))
    for row in pending:
        row["scores"] = [[next(scores), next(scores)] for _ in range(count)]
    return pending


def generate(files, base, out, workers=1, count=6, seed=1801, limit=None):
    if out.exists() or count < 2 or workers < 1 or (limit is not None and limit <= 0):
        raise ValueError("expected a new file, at least two draws and positive counts")
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for source, path in enumerate(files):
        data = list(records(path))[:limit]
        if not data or any(r["game"] != i for i, r in enumerate(data, 1)):
            raise ValueError("expected consecutive training games from one")
        for i in range(0, len(data), 8):
            jobs.append((source, data[i:i + 8], count, seed + (source << 32)))
    n = 0
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(base,)) as pool:
        for i, rows in enumerate(pool.map(batch, jobs), 1):
            append(out, rows)
            n += len(rows)
            if i % 32 == 0 or i == len(jobs):
                print("batches", i, len(jobs), "decisions", n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=1801)
    generate(**vars(p.parse_args()))
