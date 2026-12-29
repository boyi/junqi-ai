"""Generate terminal counterfactuals for contacts and a quiet reference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import replay
from junqi.models.contrast import worlds
from junqi.models.policy import load_actor
from junqi.search.pursuit import continue_games
from junqi.search.swing import CHECKPOINTS, offers
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.crossed_pairs import identity
from scripts.posterior_examples import chunks


def prefixes(r):
    """The public clock alone triggers a window. No future contact is required."""
    q = 0
    for t, e in enumerate(r["events"]):
        if q in CHECKPOINTS:
            yield t
        q = 0 if e[3] else q + 1


def sources(root, split):
    allowed = range(8) if split == "train" else [8]
    seen = set()
    for name in ("search", "extra", "mixed"):
        path = root / name / (split + ".jsonl")
        idx = 0
        for batch in chunks(records(path), allowed):
            for row in batch:
                b = row["initial"]
                key = tuple(
                    sorted([identity(b[30:]), identity([-x for x in b[:30][::-1]])])
                )
                if key in seen:
                    raise ValueError("repeated board")
                seen.add(key)
                if any(True for _ in prefixes(row)):
                    yield name, idx, row
                idx += 1


def setup(model):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(model)


@torch.no_grad()
def finish_batch(actor, views):
    """Batched masked replies. Only the referee knows the army of each game."""
    live = [s for s in views if not s.game.is_terminal()]
    while live:
        continue_games(actor, live)
        live = [s for s in live if not s.game.is_terminal()]
    return [
        {"score": (1 + s.game.get_rewards()[0]) / 2, "events": s.prefix} for s in views
    ]


def branches(actor, v, actual, actions):
    # One actual training army and two sampled armies share the same
    # public prefix. Never pass the actual army to an action selector.
    draws = list(worlds(actor.search, v, tag="endings079", count=1))
    if [k for k, _ in draws] != [0, 1]:
        raise ValueError("expected both sampling distributions")
    armies = [actual, *(b for _, b in draws)]
    sims = []
    for b in armies:
        for m in actions:
            s = Simulation(b, v.history)
            if s.decision() != v:
                raise ValueError("different observation")
            s.move(m)
            sims.append(s)
    paths = finish_batch(actor, sims)
    return [
        {"army": b, "lines": paths[i * len(actions) : (i + 1) * len(actions)]}
        for i, b in enumerate(armies)
    ]


def work(job):
    name, idx, r = job
    replay(r)
    rows = []
    used = set()
    for t in prefixes(r):
        v = decision(r, t)
        group = (
            0 if v.quiet < 24 else 1 if v.quiet < 48 else 2 if v.quiet < 68 else v.quiet
        )
        if group in used:
            continue
        actions = offers(v, neural_prior(actor, v))
        if not actions:
            continue
        used.add(group)
        p = r["first"] ^ (t % 2)
        b = r["initial"] if p == 0 else [-x for x in r["initial"][::-1]]
        rows.append(
            {
                "key": [name, idx, t],
                "quiet": v.quiet,
                "actions": actions,
                "arms": branches(actor, v, b, actions),
            }
        )
    return rows


def generate(model, root, output, workers):
    output.mkdir(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(model,)) as pool:
        for split in ("valid", "train"):
            jobs = list(sources(root, split))
            n = 0
            for j, rows in enumerate(pool.map(work, jobs), 1):
                append(output / (split + ".jsonl"), rows)
                n += len(rows)
                if j % 50 == 0 or j == len(jobs):
                    print(split, j, len(jobs), n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    generate(**vars(parser.parse_args()))
