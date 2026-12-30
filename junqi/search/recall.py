"""096. Reserve a defensive alternative before leaving a rear railway."""

from math import fsum
from random import Random
from typing import NamedTuple
from zlib import crc32

import torch

from junqi._engine import relays
from junqi.envs.game import BASES, reconstruct, rotate
from junqi.models.informed import PRIOR
from junqi.models.policy import encode
from junqi.search import counter
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation, estimates


class Comparison(NamedTuple):
    move: tuple[int, int]
    hits: int
    samples: int
    attack: float
    defence: float


def invader(v, old):
    i, j = old
    if v.board[j] or i < 40 or j > i - 10 or v.board[i] < 4 or v.quiet >= 63:
        return None
    h = v.board.index(12)
    return min(
        (k for k in range(40, 60) if v.board[k] < 0 and v.moved[k] and k not in BASES),
        key=lambda k: (abs(k % 5 - h % 5) + abs(k // 5 - h // 5), k),
        default=None,
    )


def survey(v, cell, ranks):
    """Equal stress per possible rank of a nearby intruder. No frequency claim."""
    check(v)
    e = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(e, [[1.0] * 12 for _ in ORIGINS])
    rng = Random(crc32(repr((96, v.board, v.history)).encode()))
    result = []
    for rank in sorted(ranks):
        for _ in range(3):
            for _ in range(8):
                b = opening(v)
                for j, k in sampler.draw(rng, fixed={e.at[cell]: rank}).items():
                    b[j] = -k
                try:
                    s = Simulation(b, v.history)
                except ValueError:
                    continue
                if not s.game.is_terminal() and s.decision() == v:
                    result.append((b, s))
                    break
            else:
                return []
    return result


@torch.no_grad()
def reserve(actor, v, held):
    """Rank safe alternatives without rewarding the same advance twice."""
    x = encode([v], actor.encoder.history is not None, tactical=True, informed=True).on(
        next(actor.parameters()).device
    )
    y = actor(x)[0]
    cols = [list(PRIOR).index(k) for k in ("progress", "advance")]
    bonus = (x.tactics[0][:, cols] * actor.prior[cols]).clamp_min(0).sum(1)
    adjusted = (y - bonus).tolist()
    return v.actions[
        max((i for i, m in enumerate(v.actions) if m in held), key=adjusted.__getitem__)
    ]


@torch.no_grad()
def compare(actor, v, old, alternative, samples, threats):
    """Three masked replies on each pair. Stress the attack with its known refutations."""
    sims = []
    for b, s in samples:
        other = Simulation(b, v.history)
        s.move(old)
        other.move(alternative)
        sims.extend((s, other))
    for _ in range(3):
        live = [s for s in sims if not s.game.is_terminal()]
        if not live:
            break
        views = [s.decision() for s in live]
        inputs = encode(views, informed=True).on(next(actor.parameters()).device)
        indices = actor(inputs).argmax(1).tolist()
        for s, u, k in zip(live, views, indices, strict=True):
            s.move(u.actions[k])
    points = list(estimates(actor.search, sims))
    n = len(samples)
    attack = (
        fsum(0.0 if hit else p for p, hit in zip(points[::2], threats, strict=True)) / n
    )
    return Comparison(alternative, sum(threats), n, attack, fsum(points[1::2]) / n)


def assess(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal departure")
    cell = invader(v, old)
    if cell is None:
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or d.check([old], 3, True):
        return
    pool = choices(v, guard=g) - g.hangs
    held = d.check(
        sorted(m for m in pool if m[1] >= 40 and not v.board[m[1]] and m != old),
        3,
        True,
    )
    if not held:
        return
    # Absence of a hold proof alone is insufficient. Look for a concrete
    # three-turn refutation on at least one replay-compatible hypothesis.
    samples = survey(v, cell, g.known[cell])
    threats = [
        relays(s.game.get_global_state()[0], v.quiet, [old])[0] for _, s in samples
    ]
    if any(threats):
        return compare(actor, v, old, reserve(actor, v, held), samples, threats)


def change(actor, v, old, *, single=False):
    check(v)
    if 9 in v.board:
        return
    result = assess(actor, v, old)
    # A single sampled refutation can be an outlier. The ablation
    # accepts it while keeping candidate generation and scoring fixed.
    if result and (single or result.hits >= 2) and result.defence > result.attack:
        return result


def decide(actor, v, state=counter.EMPTY, *, single=False):
    old, q = counter.decide(actor, v, state)
    if q.kind == "base" and state == counter.EMPTY:
        review = change(actor, v, old, single=single)
        if review:
            # The existing siege policy can maintain this very same proof
            # using only the public replies that subsequently arrive.
            return old, counter.Turn(review.move, counter.State(2), "recall"), review
    return old, q, None


class RecallPlayer(counter.CounterPlayer):
    def step(self, own, side, first, events, state=counter.EMPTY):
        v = reconstruct(own, side, first, events)
        _, q, _ = decide(self.actor, v, state)
        return rotate(q.move, side), q.state
