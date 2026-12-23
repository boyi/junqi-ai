"""Compare two opening actions at a public prefix of a training game."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import bucket, private_setup, reconstruct, replay
from junqi.models.policy import encode, load_actor
from junqi.search.endgame import endgame_prior, terminal_moves
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.tree import Simulation
from junqi.training.storage import append, records


def check_game(record):
    board = record["initial"]
    if (
        record["players"] != ["a", "b"]
        or max(bucket(board[30:]), bucket([-x for x in board[:30][::-1]])) >= 8
    ):
        raise ValueError("expected training self-play")
    replay(record)


def decision(record, ply):
    side = record["first"] ^ (ply % 2)
    return reconstruct(
        private_setup(record["initial"], side), side, record["first"], record["events"][:ply]
    )


@torch.no_grad()
def propose(actor, v, rng):
    """Choose before looking at either the hidden layout or the recorded move."""
    evidence = Evidence(v.history)
    guard = Guard(v, evidence)
    if guard.forced or guard.danger or len(guard.allowed) < 2 or terminal_moves(v, guard)[0]:
        return
    pred = actor.search.ranks(torch.tensor([evidence.features()]))[0].softmax(-1).tolist()
    rows = dict(zip(ORIGINS, pred, strict=True))
    cells = {x: rows[t] for x, t in evidence.at.items()}
    prior = actor(encode([v], informed=True)).softmax(1)[0].tolist()
    prior = guard.adjust(v, prior, evidence, pred, defend=True, clearance=True, flag_route=True)
    prior = endgame_prior(v, guard, prior, cells)
    order = sorted((k for k, p in enumerate(prior) if p), key=lambda k: -prior[k])
    if len(order) > 1:
        # Half the time explore beyond the runner-up, including low-prior moves.
        k = order[1] if rng.random() < 0.5 else rng.choice(order[1:])
        return v.actions[order[0]], v.actions[k]


@torch.no_grad()
def finish(actor, sims):
    """Use the same frozen, masked rollout policy on both sides to the terminal."""
    live = [s for s in sims if not s.game.is_terminal()]
    while live:
        views = [s.decision() for s in live]
        indices = actor(encode(views, informed=True)).argmax(1).tolist()
        for s, v, k in zip(live, views, indices, strict=True):
            s.move(v.actions[k])
        live = [s for s in live if not s.game.is_terminal()]
    return [(1 + s.game.get_rewards()[0]) / 2 for s in sims]


def batch(actor, games, seed, stride):
    pairs, sims = [], []
    for record in games:
        check_game(record)
        rng = Random(seed + record["game"])
        for ply in range(rng.randrange(stride), len(record["events"]), stride):
            v = decision(record, ply)
            actions = propose(actor, v, rng)
            if not actions:
                continue
            pairs.append({"game": record["game"], "ply": ply, "actions": actions})
            # Only the offline referee receives this layout. Both branches see
            # the very same world. Neither uses the recorded continuation.
            board = record["initial"]
            if record["first"] ^ (ply % 2):
                board = [-x for x in board[::-1]]
            for action in actions:
                sim = Simulation(board, v.history)
                sim.move(action)
                sims.append(sim)
    scores = finish(actor, sims)
    for i, pair in enumerate(pairs):
        pair["scores"] = scores[2 * i : 2 * i + 2]
    return pairs


def initialize():
    global policy
    torch.set_num_threads(1)
    policy = load_actor(Path(__file__).resolve().parents[1] / "web/tactic010.pt")


def collect(args):
    return batch(policy, *args)


def generate(games, out, workers=1, seed=1107, stride=15):
    if out.exists() or stride <= 0 or workers <= 0:
        raise ValueError("expected a new path, positive stride and worker count")
    data = list(records(games))
    if not data or any(r["game"] != i for i, r in enumerate(data, 1)):
        raise ValueError("expected consecutive training games from one")
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(data[i : i + 16], seed, stride) for i in range(0, len(data), 16)]
    with ProcessPoolExecutor(workers, initializer=initialize) as pool:
        for i, pairs in enumerate(pool.map(collect, jobs), 1):
            append(out, pairs)
            if i % 32 == 0:
                print("games", i * 16, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=1107)
    p.add_argument("--stride", type=int, default=15)
    generate(**vars(p.parse_args()))
