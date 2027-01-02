"""Can an officer that wins the first fight be taken without our counter?"""

from dataclasses import dataclass
from random import Random

import torch

from junqi._engine import moves
from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, Action, reconstruct, rotate
from junqi.models.engagement import posterior
from junqi.models.flag_signal import draws
from junqi.search import blockade, mine_guard
from junqi.search.advance140 import State
from junqi.search.evidence import Evidence, combat
from junqi.search.opening_vote import mirror
from junqi.search.paired_reply import check
from junqi.search.rail_escape import free
from junqi.search.reflection import action, square
from junqi.search.rescue import Defence
from junqi.search.sampling import Sampler, opening, supported
from junqi.search.tree import Simulation
from junqi.training.branches import finish

MODES = ("prior", "search")
SEEDS = (21101, 21102)


@dataclass(frozen=True)
class Reply:
    source: int
    ranks: tuple[int, ...]
    # Ranks of the answering piece which we could remove on the third ply.
    recoverable: tuple[int, ...]


def replies(v, old):
    """Require one enemy source that works in every first-win completion.

    Exclude equal exchanges from our third-ply recovery, since the two
    participants have already left the board. Use the real occupancy after each move so an
    uncovered railway also counts.
    """
    check(v)
    if old not in v.actions:
        raise ValueError("illegal attack")
    i, j = old
    rank = v.board[i]
    if rank not in range(5, 10) or j in BASES or v.board[j] != -13:
        return ()
    # An engineer cannot remove this officer, even by turning on a railway.
    board = [-2 if r < 0 else r for r in v.board]
    board[i], board[j] = 0, rank
    attackers = sorted(x for x, y in moves(board, 1) if y == j)
    if not attackers:
        return ()
    before = supported(Evidence(v.history))
    if not any(combat(rank, r) == 1 for r in before[j]):
        return ()
    # Winning with an ordinary officer can never kill the enemy commander.
    # Re-match the full inventory, including the token that just died.
    after = supported(Evidence((*v.history, (0, i, j, 1, rank, -1, -1))))
    out = []
    for x in attackers:
        ranks = tuple(sorted(after[x]))
        if not all(2 <= r <= 10 and combat(r, rank) in (1, 3) for r in ranks):
            continue
        answer = board.copy()
        answer[x], answer[j] = 0, -2
        support = [answer[a] for a, b in moves(answer, 0) if b == j]
        can_return = tuple(
            r
            for r in ranks
            if combat(r, rank) == 1 and any(combat(t, r) in (1, 3) for t in support)
        )
        out.append(Reply(x, ranks, can_return))
    return tuple(out)


def exposed(v, known, officer, move):
    """An immediate hit or trade on the waiting officer or the quiet mover."""
    i, j = move
    if move not in v.actions or v.board[j] or officer == j:
        raise ValueError("expected a quiet alternative")
    after = list(v.board)
    after[i], after[j] = 0, after[i]
    targets = {j} if officer == i else {officer, j}
    for special in (False, True):
        proxy = 1 if special else 2
        board = [-proxy if t < 0 else t for t in after]
        for x, y in moves(board, 1):
            if y in targets and any(
                (r == 1) == special and r <= 10 and combat(r, board[y]) in (1, 3)
                for r in known[x]
            ):
                return True
    return False


@dataclass(frozen=True)
class Offer:
    threats: tuple[Reply, ...]
    options: tuple[Action, ...]

    def reflected(self):
        return Offer(
            tuple(
                sorted(
                    (
                        Reply(square(r.source), r.ranks, r.recoverable)
                        for r in self.threats
                    ),
                    key=lambda r: r.source,
                )
            ),
            tuple(map(action, self.options)),
        )


@torch.no_grad()
def propose(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal reference")
    if v.quiet >= 65 or not v.history:
        return
    rs = replies(v, old)
    if not rs or all(r.recoverable for r in rs):
        return
    flip = v.board.index(12) == 56
    w, m = (mirror(v), action(old)) if flip else (v, old)
    d = Defence(w)
    g = d.guard
    if (
        g.forced
        or g.danger
        or g.probes
        or m not in g.allowed
        or blockade.analyze(w, m).can_win
    ):
        return
    prior = dict(zip(w.actions, neural_prior(actor, w), strict=True))
    candidates = []
    for q in sorted(w.actions, key=prior.get, reverse=True):
        _, j = q
        if (
            q not in g.allowed
            or w.board[j]
            or j in BASES
            or exposed(w, g.known, m[0], q)
            or not mine_guard.holds(d, q, 3, 24000)
        ):
            continue
        candidates.append(action(q) if flip else q)
        if len(candidates) == 3:
            break
    if candidates:
        return Offer(rs, tuple(candidates))


def pick(scores):
    """Require an improvement over the attack under both samplers."""
    if (
        len(scores) != 2
        or not scores[0]
        or len(scores[0]) != len(scores[1])
        or any(x not in {i / 2 for i in range(17)} for row in scores for x in row)
    ):
        raise ValueError("invalid paired scores")

    def key(k):
        delta = [row[k] - row[0] for row in scores]
        return min(delta), sum(delta)

    best = max(range(len(scores[0])), key=key)
    return best if key(best)[0] > 0 else 0


def batch(actor, v, choices, boards):
    sims = []
    for board in boards:
        for movement in choices:
            sim = Simulation(board, v.history)
            if sim.game.is_terminal() or sim.decision() != v:
                raise ValueError("changed private observation")
            sim.move(movement)
            sims.append(sim)
    if len(sims) != len(choices) * 8:
        raise ValueError("incomplete rollout batch")
    results = finish(actor, sims)
    return tuple(sum(results[i :: len(choices)]) for i in range(len(choices)))


def weighted(search, v):
    evidence = Evidence(v.history, stable_sampling=True)
    estimate = posterior(search, v, evidence, search.distribution(evidence, v.history))
    sampler = Sampler(evidence, estimate.tolist())
    rng = Random(SEEDS[0])
    for _ in range(8):
        army = opening(v)
        for token, rank in sampler.draw(rng).items():
            army[token] = -rank
        yield army


@torch.no_grad()
def compare(actor, v, old, q):
    """One learned distribution, one unweighted matching sampler. Same worlds per move."""
    check(v)
    options = (old, *q.options)
    if not set(options) <= set(v.actions) or len(options) != len(set(options)):
        raise ValueError("bad choices")
    if v.board.index(12) == 56:
        v = mirror(v)
        options = tuple(map(action, options))
    return (
        batch(actor, v, options, weighted(actor.search, v)),
        batch(actor, v, options, draws(v, 8, SEEDS[1])),
    )


class Player:
    """One opportunity per game. Rejection keeps the original pending state."""

    def __init__(self, base, mode="search"):
        if mode not in MODES:
            raise ValueError("unknown selection rule")
        self.base, self.mode = base, mode
        self.record = None

    def step(self, own, seat, first, h, pending=None):
        args = own, seat, first, h
        raw, post = self.base.step(*args, pending)
        if (
            self.record is not None
            or not free(pending)
            or not isinstance(post, State)
            or not free(post)
        ):
            return raw, post
        v = reconstruct(*args)
        old = rotate(raw, seat)
        q = propose(self.base.actor, v, old)
        if q is None:
            return raw, post
        scores = compare(self.base.actor, v, old, q) if self.mode == "search" else None
        k = pick(scores) if scores is not None else 1
        self.record = len(h), old, q, scores, k
        if not k:
            return raw, post
        move = q.options[k - 1]
        return rotate(move, seat), mine_guard.Pending(post, v, move, 2)
