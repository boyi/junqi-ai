"""Replay the last enemy choice in paired, privately sampled armies."""

from collections import deque
from dataclasses import dataclass
from math import fsum, isfinite
from random import Random
from zlib import crc32

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import rotate
from junqi.search import rail_alarm as rail
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import Sampler, opening, token_support
from junqi.search.tree import Simulation

COUNT = 8
MODES = ("search", "policy", "belief", "wide")


def change(army, options, token, target, rng):
    """A shortest alternating cycle preserves inventory and all other slots."""
    old = army[token]
    if old == target or target not in options[token]:
        raise ValueError("expected another supported rank")
    # Giving this token the target creates a deficit of its old rank.
    q = deque([(target, {token: target})])
    seen = {target}
    while q:
        rank, path = q.popleft()
        edges = [
            (i, r)
            for i in sorted(army)
            if army[i] == rank
            for r in sorted(options[i])
            if r not in seen
        ]
        rng.shuffle(edges)
        for i, r in edges:
            if r in seen:
                continue
            update = {**path, i: r}
            if r == old:
                return {**army, **update}
            q.append((r, update))
            seen.add(r)
    raise ValueError("unsupported counterfactual")


def pairs(v, k, rows, n):
    check(v)
    if not v.history or v.history[-1][0] != 1 or n < 1:
        raise ValueError("expected an observed enemy move")
    evidence = Evidence(v.history, stable_sampling=True)
    token = evidence.at[k]
    options = token_support(evidence)
    ranks = sorted(options[token])
    if 1 not in ranks or len(ranks) < 2:
        raise ValueError("no uncertainty about engineer")
    row = rows[ORIGINS.index(token)]
    mass = [row[r - 1] for r in ranks]
    if any(x < 0 or not isfinite(x) for x in mass) or fsum(mass) <= 0:
        raise ValueError("invalid distribution")
    p = mass[0] / fsum(mass)
    rng = Random(crc32(str(("intent135", v.board, v.history, k)).encode()))
    sampler = Sampler(evidence, rows)
    for j in range(n):
        other = rng.choices(
            ranks[1:], weights=mass[1:] if fsum(mass[1:]) > 0 else None
        )[0]
        x, y = (1, other) if j % 2 == 0 else (other, 1)
        a = sampler.draw(rng, fixed={token: x})
        b = change(a, options, token, y, rng)
        yield (p, a, b) if x == 1 else (p, b, a)


def opponent(v, army):
    initial = opening(v)
    for i, r in army.items():
        initial[i] = -r
    sim = Simulation(initial, v.history[:-1])
    other = sim.decision()
    check(other)
    observed = rotate(v.history[-1][1:3], 1)
    if observed not in other.actions:
        raise ValueError("action incompatible with sampled army")
    sim.move(observed)
    if sim.decision() != v:
        raise ValueError("changed observation")
    return other, observed


@dataclass(frozen=True)
class Reading:
    source: int
    prior: float
    search: tuple[int, int]
    policy: tuple[int, int]
    edits: int

    def estimate(self, method):
        # Smooth both match counts. The two arms have equal sample size.
        yes, no = getattr(self, method)
        a = self.prior * (yes + 0.5)
        return a / (a + (1 - self.prior) * (no + 0.5))

    def accepts(self, mode):
        if mode == "wide":
            return True
        if mode == "belief":
            return self.estimate("search") >= 1 / 12
        if mode not in ("policy", "search"):
            raise ValueError("invalid evidence mode")
        yes, no = getattr(self, mode)
        return yes - no >= 2


@torch.no_grad()
def read(actor, v, k):
    check(v)
    ev = Evidence(v.history)
    rows = actor.search.distribution(ev, v.history).tolist()
    policy = [0, 0]
    search = [0, 0]
    edits = 0
    for p, a, b in pairs(v, k, rows, COUNT):
        edits += sum(a[t] != b[t] for t in a)
        for i, army in enumerate((a, b)):
            other, move = opponent(v, army)
            prior = neural_prior(actor, other)
            policy[i] += int(other.actions[prior.index(max(prior))] == move)
            refined = actor.search.refine(actor, other, prior)
            search[i] += int(other.actions[refined.index(max(refined))] == move)
    return Reading(k, p, tuple(search), tuple(policy), edits)


@dataclass(frozen=True)
class Plan(rail.Plan):
    readings: tuple[Reading, ...]

    def accept(self, mode):
        return any(d.accepts(mode) for d in self.readings)


def propose(actor, v, old):
    c = rail.propose(actor, v, old)
    if not c:
        return None
    readings = tuple(read(actor, v, s.source) for s in c.signals)
    return Plan(c.root, c.old, c.move, c.signals, c.holds_three, readings)
