"""098. Compare answering a lost exchange with upgrading or declining it."""

from math import fsum
from random import Random
from typing import NamedTuple
from zlib import crc32

import torch

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import CAMPS, reconstruct, rotate
from junqi.models.survivor import candidate, encode, evidence, forecast, restore, victim
from junqi.search import counter, recall
from junqi.search.evidence import Evidence
from junqi.search.exchange import trade
from junqi.search.paired import advance
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation, estimates


class Choice(NamedTuple):
    move: tuple[int, int]
    reason: str
    loss: float
    ranks: tuple[int, ...]
    gains: tuple[float, ...]
    early: float
    late: float
    stress: float


def alternatives(v, old, prob, cost):
    i, j = old
    r = v.board[i]
    loss = sum(prob[r - 1 :])
    upgrades = []
    for a, b in v.actions:
        k = v.board[a]
        if b != j or k <= r or (k == 10 and sum(prob[4:]) < 0.8):
            continue
        # A stronger piece can itself be lost and must offer a real improvement.
        if sum(prob[r - 1 : k - 1]) < 0.15:
            continue
        gain = fsum(
            p * (trade(k, h, cost) - trade(r, h, cost)) for h, p in enumerate(prob, 2)
        )
        if gain > 0.1:
            upgrades.append((gain, (a, b)))
    chase = victim(v.history)[2] and i in CAMPS
    pause = r >= 5 and (loss >= 0.70 or chase)
    return sorted(upgrades, reverse=True), pause


def covered(v, old, wait, known):
    """Could a superior officer win either exposed piece without an answer?

    Ranks 2 through 9 share movement geometry. Checking the largest compatible
    officer per source covers all smaller officers for the same reply. An
    engineer cannot beat a mobile piece outright. A bomb trades both pieces.
    """
    check(v)
    a, b = wait
    if wait not in v.actions or v.board[b] or old not in v.actions:
        raise ValueError("expected a legal quiet alternative")
    if v.quiet >= 69:
        return False
    board = list(v.board)
    board[b], board[a] = board[a], 0
    protected = {b} if a == old[0] else {old[0], b}
    for cell, ranks in known.items():
        board[cell] = -max((r for r in ranks if 2 <= r <= 9), default=13)
    for src, dst in moves(board, 1):
        if dst not in protected or not board[dst] < -board[src] <= 9:
            continue
        after = board.copy()
        after[dst], after[src] = after[src], 0
        if not any(y == dst and after[x] >= -after[dst] for x, y in moves(after, 0)):
            return False
    return True


def substitute(actor, v, old, prob, *, exposed=False):
    upgrades, pause = alternatives(v, old, prob, actor.search.material)
    if not upgrades and not pause:
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or g.wins or g.mates:
        return
    safe = choices(v, guard=g) - g.hangs - g.losses - g.waste
    for _, m in upgrades:
        if m in safe and d.check([m], 3, True):
            return m, "upgrade"
    if not pause:
        return
    i, j = old
    options = [
        m
        for m in v.actions
        if m in safe
        and m[1] != j
        and not v.board[m[1]]
        and (i not in CAMPS or m[0] != i)
    ]
    if not options:
        return
    prior = neural_prior(actor, v)
    for m in sorted(options, key=lambda m: -prior[v.actions.index(m)])[:4]:
        if (exposed or covered(v, old, m, g.known)) and d.check([m], 3, True):
            return m, "wait"


def hypotheses(actor, v, cell, ranks):
    """Balance the survivor ranks without discarding spent rank slots."""
    e = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(e, evidence(actor, v, e).tolist())
    rng = Random(crc32(repr((98, v.board, v.history)).encode()))
    boards = []
    for rank in ranks:
        for _ in range(3):
            for _ in range(10):
                b = opening(v)
                for t, r in sampler.draw(rng, fixed={e.at[cell]: rank}).items():
                    b[t] = -r
                try:
                    sim = Simulation(b, v.history)
                except ValueError:
                    continue
                if not sim.game.is_terminal() and sim.decision() == v:
                    boards.append(b)
                    break
            else:
                return []
    return boards


@torch.no_grad()
def compare(actor, v, old, alternative, ranks, prob):
    """Every possible rank gets paired rollouts. The root action is shared."""
    move, reason = alternative
    boards = hypotheses(actor, v, old[1], ranks)
    if not boards:
        return
    sims = []
    for b in boards:
        for action in (old, move):
            s = Simulation(b, v.history)
            s.move(action)
            sims.append(s)
    weights = [prob[r - 2] for r in ranks]
    margins = []
    for ply in range(2, 9):
        advance(actor.search.replies if ply <= 3 else actor, sims)
        if ply in (4, 8):
            values = list(estimates(actor.search, sims))
            changes = [b - a for a, b in zip(values[::2], values[1::2], strict=True)]
            gains = tuple(
                fsum(changes[j : j + 3]) / 3 for j in range(0, len(changes), 3)
            )
            margins.append(fsum(w * g for w, g in zip(weights, gains, strict=True)))
    return Choice(
        move,
        reason,
        fsum(prob[v.board[old[0]] - 1 :]),
        ranks,
        gains,
        *margins,
        fsum(gains) / len(gains),
    )


@torch.no_grad()
def assess(actor, nets, v, old, *, exposed=False):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reply")
    if not candidate(v, old):
        return
    x = encode(actor, v, old)
    if not x:
        return
    p = (
        forecast(nets, torch.tensor([x], dtype=torch.float32))[0].tolist()
        if nets
        else x[8:16]
    )
    alternative = substitute(actor, v, old, p, exposed=exposed)
    if not alternative:
        return
    ranks = tuple(i for i, ok in enumerate(x[:8], 2) if ok)
    return compare(actor, v, old, alternative, ranks, p)


def change(actor, nets, v, old, *, unfiltered=False, exposed=False):
    review = assess(actor, nets, v, old, exposed=exposed)
    if review and (
        unfiltered or (review.early > 0 and review.late > 0 and review.stress > 0)
    ):
        return review


def decide(actor, nets, v, state=counter.EMPTY, *, unfiltered=False, exposed=False):
    _, q, _ = recall.decide(actor, v, state)
    if state == counter.EMPTY and q.kind == "base":
        review = change(actor, nets, v, q.move, unfiltered=unfiltered, exposed=exposed)
        if review:
            return q, counter.Turn(review.move, counter.EMPTY, review.reason), review
    return q, q, None


class SequencePlayer(recall.RecallPlayer):
    def __init__(self, path, weights):
        super().__init__(path)
        self.nets = restore(torch.load(weights, map_location="cpu", weights_only=True))

    def step(self, own, side, first, events, state=counter.EMPTY):
        v = reconstruct(own, side, first, events)
        _, q, _ = decide(self.actor, self.nets, v, state)
        return rotate(q.move, side), q.state
