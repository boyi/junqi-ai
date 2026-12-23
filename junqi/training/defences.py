"""Counterfactual Monte Carlo labels from training games, including pruned moves."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi._engine import raids
from junqi.envs.game import Memory, private_setup
from junqi.models.policy import encode, load_actor
from junqi.search.defences import danger, features, options, sample
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.tree import Simulation
from junqi.training.branches import check_game, finish
from junqi.training.paired import branches
from junqi.training.storage import append, records


def explore(x, rng):
    """Cover the actor's first choice, plausible defences, and exploratory moves."""
    actions = list(range(len(x)))
    safe = [k for k in actions if x[k, 0] == x[:, 0].min()]
    ids = [
        max(actions, key=lambda k: x[k, 4]),
        max(safe, key=lambda k: x[k, 4]),
        max(safe, key=lambda k: x[k, 1]),
        max(actions, key=lambda k: x[k, 1]),
    ]
    rng.shuffle(actions)
    return list(dict.fromkeys(ids + actions))[:6]


@torch.no_grad()
def proposal(actor, v, rng):
    e = Evidence(v.history)
    g = Guard(v, e)
    if g.danger or g.forced or len(g.allowed) < 2:
        return
    rows = actor.search.distribution(e, v.history).tolist()
    by_token = dict(zip(ORIGINS, rows, strict=True))
    breaches = set()
    g.exposure(v, {i: by_token[t] for i, t in e.at.items()}, breaches=breaches)
    moves = options(v, g, breaches)
    if len(moves) < 2:
        return
    stream = sample(v, e, rows)
    boards = [next(stream) for _ in range(4)]
    few = danger(v, boards, moves)
    if max(few) == min(few):
        return
    boards.extend(stream)
    counts = danger(v, boards, moves)
    if max(counts) == min(counts):
        return
    prior = actor(encode([v], informed=True)).softmax(1)[0].tolist()
    x = features(actor.search.value, v, moves, prior, boards, counts)
    ids = explore(x, rng)
    return [moves[i] for i in ids], x[ids].tolist()


def select(actor, rec, seed):
    check_game(rec)
    rng = Random(seed + rec["game"])
    # Vary the first prefix inspected. Half of the games also admit distant
    # rail attacks with no enemy piece yet on the player's half of the board.
    skip = rng.randrange(6)
    local = rng.randrange(2)
    mem = [Memory(private_setup(rec["initial"], p), p, rec["first"]) for p in (0, 1)]
    for k, event in enumerate(rec["events"]):
        p = event[0]
        v = mem[p].decision()
        if v.quiet < 24 and (not local or min(v.board[40:]) < 0):
            if skip:
                skip -= 1
            else:
                result = proposal(actor, v, rng)
                if result:
                    # Commit to the compared actions before accessing the true
                    # army. Only the offline teacher may use it for labels.
                    moves, x = result
                    initial = rec["initial"]
                    if p:
                        initial = [-r for r in initial[::-1]]
                    sims = branches(v, moves, [initial])
                    board = Simulation(initial, v.history).game.get_global_state()[0]
                    return dict(game=rec["game"], ply=k, actions=moves, x=x,
                                raids=raids(board, v.quiet, moves)), sims
        for m in mem:
            m.push(event)


def initialize(base):
    global policy
    torch.set_num_threads(1)
    policy = load_actor(base)


def batch(job):
    source, games, seed = job
    pending, sims = [], []
    for game in games:
        result = select(policy, game, seed)
        if result:
            row, continuations = result
            pending.append(dict(row, source=source))
            sims.extend(continuations)
    scores = iter(finish(policy, sims))
    for row in pending:
        row["scores"] = [next(scores) for _ in row["actions"]]
    return pending


def generate(files, base, out, workers, seed, limit):
    if out.exists() or workers < 1 or limit <= 0:
        raise ValueError("expected a new output file and positive counts")
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for source, file in enumerate(files):
        games = list(records(file))[:limit]
        if not games or any(g["game"] != i for i, g in enumerate(games, 1)):
            raise ValueError("expected consecutive training games from one")
        for i in range(0, len(games), 16):
            jobs.append((source, games[i:i + 16], seed + (source << 32)))
    n = 0
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(base,)) as pool:
        for i, rows in enumerate(pool.map(batch, jobs), 1):
            append(out, rows)
            n += len(rows)
            if i % 8 == 0 or i == len(jobs):
                print(i, len(jobs), n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=2001)
    p.add_argument("--limit", type=int, default=4096)
    generate(**vars(p.parse_args()))
