"""Estimate a paired terminal return before deciding whether to keep two movers."""

from dataclasses import dataclass
from functools import lru_cache

import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.models.choice_belief import distribution
from junqi.models.engagement import posterior
from junqi.search import active, outlast
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.paired_reply import check
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation

COUNT = 12
DEPTH = 4


@torch.no_grad()
def sample(actor, nets, v, *, count=COUNT, seed=15001):
    """Draw joint flags and mines, then match the full inventory including casualties."""
    check(v)
    ev = Evidence(v.history, stable_sampling=True)
    search = actor.search
    rows = posterior(search, v, ev, search.distribution(ev, v.history))
    layouts = distribution(nets, v.history)
    return complete(
        v, Sampler(ev, rows.tolist()), layouts.tolist(), seed=seed, count=count
    )


def policy(actor):
    """The cache is local to one root. Each key contains one player's entire view."""

    @lru_cache(maxsize=512)
    def choose(view, searched):
        check(view)
        p = (probabilities if searched else neural_prior)(actor, view)
        return view.actions[p.index(max(p))]

    @lru_cache(maxsize=128)
    def second(view, move, required):
        extra = required or bool(
            active.options(active.p.Defence(view), view.actions, 1, True)
        )
        return outlast.follow(actor, view, move, extra), extra

    def step(view, ply, depth, protecting, extra):
        move = choose(view, ply <= depth)
        if protecting and ply == 2:
            return second(view, move, extra)
        if protecting and ply == 4 and extra:
            move = active.p.finish(actor, view, move, 1)
        return move, extra

    return step


@dataclass(frozen=True)
class Result:
    score: float
    depleted: bool
    taken: bool
    reply: tuple


def result(v, line, score, short):
    reply = line[1] if len(line) > 1 else ()
    after = outlast.after(list(v.board), *line[0][1:3])
    taken = bool(reply and reply[3] in (1, 3) and 1 <= after[reply[2]] <= 10)
    return Result(score, short or (score == 0 and len(line) <= 4), taken, reply)


def play(step, v, q, b, depth, protect):
    sim = Simulation(b, v.history)
    if sim.game.is_terminal() or sim.game.current_player() or sim.decision() != v:
        raise ValueError("wrong information set")
    sim.move(q.move if protect else q.old)
    extra = q.extra
    short = False
    while not sim.game.is_terminal():
        u = sim.decision()
        ply = len(sim.prefix)
        if ply in (2, 4) and len({i for i, _ in u.actions}) < 2:
            short = True
        move, extra = step(u, ply, depth, protect, extra)
        sim.move(move)
    score = (1 + sim.game.get_rewards()[0]) / 2
    r = result(v, sim.prefix, score, short)
    if protect and r.depleted:
        raise ValueError("broken mobility commitment")
    return r, sim.prefix


@torch.no_grad()
def simulate(actor, nets, v, q, *, depths=(0, DEPTH), audit=None):
    """No sampled world chooses the root move. Reduce results after both arms finish."""
    check(v)
    if (
        not v.history
        or q.old == q.move
        or any(m not in v.actions or v.board[m[1]] for m in (q.move, q.old))
    ):
        raise ValueError("expected two public quiet candidates")
    boards = sample(actor, nets, v)
    step = policy(actor)
    records = {}
    for depth in depths:
        pairs = []
        for b in boards:
            row = []
            for protect in (False, True):
                r, line = play(step, v, q, b, depth, protect)
                if audit is not None:
                    audit(step, b, depth, protect, r, line)
                row.append(r)
            pairs.append(tuple(row))
        records[depth] = pairs
    return records


def stats(pairs):
    if len(pairs) != COUNT:
        raise ValueError("incomplete paired returns")
    gains = [b.score - a.score for a, b in pairs]
    return [
        sum(gains) / COUNT,
        sum(x > 0 for x in gains) / COUNT,
        sum(x < 0 for x in gains) / COUNT,
        sum(a.depleted for a, _ in pairs) / COUNT,
        sum(a.taken for a, _ in pairs) / COUNT,
        sum(a.score for a, _ in pairs) / COUNT,
    ]
