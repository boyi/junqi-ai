"""Run paired 109 / 110 continuations from a masked follow-up, against 061."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.models.engagement import posterior
from junqi.models.policy import load_actor
from junqi.search import intruder, tempo
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.tree import Simulation
from scripts.check_draws import choose
from scripts.search_labels import replay_line


def fork(actor, own, events):
    """Recompute both choices without reading stored proposals or outcomes."""
    first = events[0][0]
    previous = reconstruct(own, 0, first, events[:-2])
    q = tempo.decide(actor, previous, choose(actor, previous))
    if q.pending is None or tuple(events[-2][1:3]) != q.move:
        raise ValueError("missing matching intervention")
    v = reconstruct(own, 0, first, events)
    proposal = choose(actor, v)
    left = intruder.decide(actor, v, proposal, q.pending.cover)
    right = tempo.decide(actor, v, proposal, q.pending)
    if left.move == right.move:
        raise ValueError("no change from 109")
    return v, (left.move, right.move)


@torch.no_grad()
def formations(actor, v):
    """Use different random streams and exclude formations seen by the decision."""
    check(v)
    ev = Evidence(v.history, stable_sampling=True)
    rows = posterior(
        actor.search, v, ev, actor.search.distribution(ev, v.history)
    ).tolist()
    seen = {tuple(b) for seed in tempo.SEEDS for b in tempo.draw(v, ev, rows, seed)}
    extra = []
    for seed in (1113, 1114, 1115, 1116):
        for b in tempo.draw(v, ev, rows, seed):
            key = tuple(b)
            if key in seen:
                continue
            seen.add(key)
            s = Simulation(b, v.history)
            if s.game.is_terminal() or s.decision() != v:
                raise ValueError("inconsistent alternative formation")
            extra.append(b)
            if len(extra) == 4:
                return extra
    raise ValueError("too few unused formations")


def finish(actor, v, board, move, defer):
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("wrong view")
    sim.move(move)
    pending = None
    while not sim.game.is_terminal():
        u = sim.decision()
        old = choose(actor, u)
        if sim.game.current_player():
            sim.move(old)
            continue
        if defer:
            q = tempo.decide(actor, u, old, pending)
            pending = q.pending
        else:
            q = intruder.decide(actor, u, old, pending)
            pending = q.plan
        sim.move(q.move)
    line = {"score": (1 + sim.game.get_rewards()[0]) / 2, "events": sim.prefix}
    replay_line(board, v, move, line)
    return line


def run(actor, own, events):
    v, pair = fork(actor, own, events)
    for j, b in enumerate(formations(actor, v)):
        lines = [finish(actor, v, b, m, i == 1) for i, m in enumerate(pair)]
        yield {"j": j, "board": b, "pair": pair, "lines": lines}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("views", type=Path)
    p.add_argument("case")
    args = p.parse_args()
    torch.set_num_threads(1)
    row = json.loads(args.views.read_text())[args.case]
    for result in run(load_actor(args.base), [0] * 30 + row["own"], row["events"]):
        print(json.dumps(result), flush=True)
