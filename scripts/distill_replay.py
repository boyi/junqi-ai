"""Check commander captures and engineer access without selecting by the hidden rank."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.advantage import captures_commander, shortlist
from junqi.search.balanced import assignments
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.guard import Guard
from junqi.search.minefield import blend, relevant
from junqi.search.safety import choices
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.advantage_capture import score
from scripts.rescue_replay import finish
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def opportunities(v, move):
    """Yield legal comparison moves using public constraints at this prefix."""
    i, j = move
    bombs = [m for m in v.actions if v.board[m[0]] == 10 and v.board[m[1]] < 0]
    engineers = []
    if 7 <= v.board[i] <= 9 and v.board[j] < 0 and not v.moved[j] and j < 10:
        engineers = [m for m in v.actions if v.board[m[0]] == 1 and m[1] == j]
    if not bombs and not engineers:
        return
    guard = Guard(v, Evidence(v.history))
    confirmed = [m for m in bombs if captures_commander(v, guard, m)]
    if confirmed:
        yield "commander", confirmed
    if engineers and 11 in guard.known[j] and len(guard.known[j]) > 1:
        yield "engineer", engineers


def cases(rec):
    replay(rec)
    p = rec["players"].index("new")
    mem = Memory(private_setup(rec["initial"], p), p, rec["first"])
    seen = set()
    for t, event in enumerate(rec["events"]):
        if event[0] == p:
            m = rotate(event[1:3], p)
            for name, actions in opportunities(mem.decision(), m):
                if name not in seen:
                    seen.add(name)
                    yield t, name, m, actions
        mem.push(event)
        if len(seen) == 2:
            break


@torch.no_grad()
def access(base, v, engineers):
    """Can a same-target engineer actually enter the paired comparison?"""
    search = base.search
    if search.joint is not None or search.advantage is not None:
        raise ValueError("expected the unranked 039 reference with extended defence")
    ev = Evidence(v.history)
    guard = Guard(v, ev)
    dist = probabilities(base, v)
    pair = shortlist(v, guard, dist)
    index = ORIGINS.index(ev.at[engineers[0][1]])
    pred = search.distribution(ev, v.history).tolist()
    if search.field and relevant(v, guard):
        pred = blend(ev, pred, search.field, search.share)
    order = sorted(range(len(dist)), key=dist.__getitem__, reverse=True)
    try:
        draws = assignments(v, ev, pred, tag="public-engineer", count=128)
        rate = sum(row[index] == 11 for row in draws) / len(draws)
    except ArithmeticError:
        rate = None
    return {
        "prior": pred[index][10],
        "freq": rate,
        "order": min(order.index(v.actions.index(m)) + 1 for m in engineers),
        "shortlist": pair,
        "compare": bool(pair and set(pair).intersection(engineers)),
        "safe": bool(choices(v, guard=guard).intersection(engineers)),
    }


def init(model, original, opponent, base=None):
    global candidate, old, other, reference
    reference = load_actor(base) if base else None
    torch.set_num_threads(1)
    candidate, old, other = map(load_actor, (model, original, opponent))


def compare(rec, t, kind, recorded, options):
    v = decision(rec, t)
    rng = Random(55317 + t)
    initial = best(v, invariant(old, v, rng))
    if recorded != initial:
        raise ValueError("cannot reproduce archived decision")
    chosen = best(v, invariant(candidate, v, rng))
    direct = initial if initial in options else min(options)
    detail = {}
    if reference is not None and kind == "engineer":
        detail["access"] = access(reference, v, options)
    # Only the referee below can use true ranks. Reuse the recorded score
    # for an unchanged move, with both policies frozen after the intervention.
    p = rec["events"][t][0]
    board = rec["initial"]
    if p:
        board = [-x for x in reversed(board)]
    truth = Simulation(board, v.history).game.get_global_state()[0]
    values = {initial: score(rec["result"], p)}
    for move in (chosen, direct):
        if move not in values:
            values[move] = finish(board, v, move, old, other, 1)["score"]
    return {
        **detail,
        "game": rec["game"],
        "ply": t + 1,
        "kind": kind,
        "old": initial,
        "candidate": chosen,
        "direct": direct,
        "choices": options,
        "rank": -truth[direct[1]],
        "scores": [values[m] for m in (initial, chosen, direct)],
    }


def batch(path):
    return [
        dict(folder=path.parent.name, file=path.name, **compare(r, *args))
        for r in records(path)
        for args in cases(r)
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("model", "original", "opponent"):
        p.add_argument(key, type=Path)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--base", type=Path, help="report engineer access before reranking")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    files = [f for d in a.folders for f in sorted(d.glob("*.jsonl"))]
    if not files:
        p.error("no replays")
    with ProcessPoolExecutor(
        a.workers, initializer=init, initargs=(a.model, a.original, a.opponent, a.base)
    ) as pool:
        for block in pool.map(batch, files):
            for row in block:
                print(json.dumps(row), flush=True)
