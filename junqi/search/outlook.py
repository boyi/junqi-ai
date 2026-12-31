"""Value two competing captures before and after the defender's private reply."""

from math import fsum, isfinite
from random import Random
from typing import NamedTuple

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct, rotate
from junqi.models import ambush, position_net, response
from junqi.models.position_value import features
from junqi.models.survivor import evidence
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.response import ResponsePlayer, decide, select
from junqi.search.sampling import Sampler, opening, supported
from junqi.search.tree import Simulation

MODES = ("direct", "reply", "blend", "agree")
SEED = 108031
DRAWS = 12


class Estimate(NamedTuple):
    direct: float
    reply: float

    def prefer(self, mode):
        """All numbers are expected points for the cheaper attacker minus the original."""
        if mode == "blend":
            return self.direct + self.reply > 0
        if mode == "agree":
            return min(self) > 0
        if mode in ("direct", "reply"):
            return getattr(self, mode) > 0
        raise ValueError("unknown outlook mode")


class Pair(NamedTuple):
    rank: int
    mass: float
    before: Estimate
    after: Estimate
    lines: tuple


def allocation(prior, count):
    """One trial per supported rank, then greedily reduce sum(p^2 / n)."""
    if (
        type(count) is not int
        or not prior
        or len(prior) > count
        or any(not isfinite(x) or x <= 0 for x in prior.values())
        or abs(fsum(prior.values()) - 1) > 1e-6
    ):
        raise ValueError("invalid rank probabilities or draw budget")
    n = dict.fromkeys(sorted(prior), 1)
    for _ in range(count - len(n)):
        k = max(n, key=lambda r: prior[r] ** 2 / (n[r] * (n[r] + 1)))
        n[k] += 1
    return n


@torch.no_grad()
def draws(actor, nets, v, action, count, seed):
    """106 corrects the target marginals. Match all remaining slots jointly."""
    check(v)
    rows = ambush.inputs(actor, v)
    if action not in rows or not nets:
        raise ValueError("expected an offered target and trained rank models")
    ev = Evidence(v.history, stable_sampling=True)
    j = action[1]
    ranks = sorted(supported(ev)[j])
    x = torch.tensor(
        [response.features(rows[action], response.geometry(v, action))],
        dtype=torch.float32,
    )
    p = torch.stack([net(x)[0][0].softmax(0) for net in nets]).mean(0).tolist()
    # Even a numerically negligible but feasible rank must have a branch.
    prior = {r: max(p[r - 1], 1e-9) for r in ranks}
    z = fsum(prior.values())
    prior = {r: w / z for r, w in prior.items()}
    plan = allocation(prior, count)
    sampler = Sampler(ev, evidence(actor, v, ev).tolist())
    rng = Random(seed)
    worlds = []
    for rank, n in plan.items():
        for _ in range(n):
            board = opening(v)
            for token, value in sampler.draw(rng, fixed={ev.at[j]: rank}).items():
                board[token] = -value
            worlds.append((rank, prior[rank] / n, board))
    return worlds


def leaf(sim, away):
    """Return exact root points, or value features from the last mover's seat."""
    if sim.game.is_terminal():
        return (1 + sim.game.get_rewards()[0]) / 2
    if away:
        mem = sim.opponent
        return features(mem.board[::-1], mem.history, mem.quiet)
    board, _, quiet = sim.game.get_observation(0)
    return features(board, sim.history, quiet)


def branch(board, v, action, respond):
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("sample changes observation")
    sim.move(action)
    direct = leaf(sim, False)
    if sim.game.is_terminal():
        return (direct, direct), sim.prefix
    u = sim.decision()
    check(u)
    sim.move(respond(u))
    return (direct, leaf(sim, True)), sim.prefix


def resolve(values, leaves):
    live = [x for row in leaves for x in row if isinstance(x, list)]
    if live:
        y, _ = position_net.predict(values, torch.tensor(live, dtype=torch.float32))
        pred = iter(y.mean(0).tolist())

    def score(x, away):
        if not isinstance(x, list):
            return x
        own = next(pred)
        return 1 - own if away else own

    return [Estimate(score(a, False), score(b, True)) for a, b in leaves]


def difference(pairs):
    rows = list(pairs)
    if not rows or abs(fsum(p.mass for p in rows) - 1) > 1e-6:
        raise ValueError("expected one complete distribution")
    return Estimate(
        *(fsum(p.mass * (p.after[k] - p.before[k]) for p in rows) for k in range(2))
    )


@torch.no_grad()
def compare(actor, nets, values, v, old, alt, *, count=DRAWS, seed=SEED):
    check(v)
    if (
        old not in v.actions
        or alt not in v.actions
        or old[1] != alt[1]
        or not 7 <= v.board[old[0]] <= 9
        or not 2 <= v.board[alt[0]] <= 6
    ):
        raise ValueError("expected two legal attacks on the same offer")
    worlds = draws(actor, nets, v, old, count, seed)
    leaves, lines = [], []

    def respond(u):
        p = probabilities(actor, u)
        return u.actions[p.index(max(p))]

    for _, _, board in worlds:
        for m in (old, alt):
            row, events = branch(board, v, m, respond)
            leaves.append(row)
            lines.append(events)
    points = iter(resolve(values, leaves))
    pairs = tuple(
        Pair(r, w, next(points), next(points), tuple(lines[i : i + 2]))
        for i, (r, w, _) in zip(range(0, len(lines), 2), worlds, strict=True)
    )
    return difference(pairs), pairs


class OutlookPlayer(ResponsePlayer):
    """Call step with one private setup, the public moves and this seat's used bit."""

    def __init__(self, base, ranking, weights, value, *, mode="blend"):
        if mode not in MODES:
            raise ValueError("unknown outlook mode")
        super().__init__(base, ranking, weights)
        self.values = position_net.load(value)["contact"]
        self.mode = mode

    def forecast(self, v, old, q):
        if select(v, old, q) == old:
            return None
        return compare(self.actor, self.nets, self.values, v, old, q.move)

    def step(self, own, side, first, events, used=False):
        v = reconstruct(own, side, first, events)
        old, q = decide(self.actor, self.rankers, self.nets, v, used)
        report = self.forecast(v, old, q)
        hit = report is not None and report[0].prefer(self.mode)
        return rotate(q.move if hit else old, side), used or q is not None
