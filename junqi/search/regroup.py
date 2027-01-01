"""Keep a threat in mind across intervening moves, from public history only."""

from dataclasses import dataclass, field

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Action, View, reconstruct, rotate
from junqi.models.riposte import predict
from junqi.search import advance140, front_cover, pursuit, riposte
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired_reply import check
from junqi.search.sampling import opening

WINDOW = 12


def track(start, target, tail):
    """First officer vs original stationary target. Never inherit a dead token."""
    for away, i, j, c, *_ in tail:
        if (away and i == target) or (not away and j == target and c != 2):
            return None
        if away and j == start and c in (1, 3):
            return None
        if not away and i == start:
            if c in (2, 3):
                return None
            start = j
    return start, target


def defenders(v, attack):
    """Identify possible recapturers by starting square, not by guessed rank."""
    check(v)
    ev = Evidence(v.history)
    g = Guard(v, ev)
    return frozenset(
        ev.at[i] for i, j, _ in riposte.challenges(g, attack) if j == attack[1]
    )


@dataclass(frozen=True)
class Watch:
    root: View
    attack: Action
    played: Action

    def due(self, v):
        check(v)
        n = len(self.root.history)
        h = v.history[n:]
        if (
            not h
            or len(h) % 2
            or self.root.history != v.history[:n]
            or h[0][:3] != (0, *self.played)
            or opening(v) != opening(self.root)
        ):
            raise ValueError("unrelated continuation")
        if len(h) >= WINDOW:
            return None
        return track(*self.attack, h)


@dataclass(frozen=True)
class State:
    base: advance140.State = field(default_factory=advance140.State)
    decided: bool = False
    watch: Watch | None = None


def options(v, m, g):
    """Develop another piece without a direct reversal or a known free loss."""
    check(v)
    if v.quiet >= 60 or g.forced or g.danger or g.probes:
        return []
    return [
        (i, j)
        for i, j in v.actions
        if i != m[0]
        and not v.board[j]
        and (i, j) in g.allowed
        and not any(e[:3] == (0, j, i) for e in v.history[-4:])
        and not conceded(g, (i, j))
    ]


def develop(base, v, m):
    check(v)
    g = Guard(v, Evidence(v.history))
    routes = options(v, m, g)
    if not routes:
        return
    prior = dict(zip(v.actions, neural_prior(base.actor, v), strict=True))
    # Only prove the moves we might actually play, in deterministic order.
    for a in sorted(routes, key=lambda k: (-prior[k], k)):
        if pursuit.screen(v, m, [a], require_three=True):
            return a


@dataclass(frozen=True)
class Renewal:
    still: frozenset[int]
    risk: float
    move: Action | None


def assess(base, model, watch, v, m):
    """At the first retry, ask if a former defender can still recapture."""
    if watch.due(v) != m or m not in v.actions or not riposte.valid(v.board, m):
        raise ValueError("not a retry")
    still = defenders(watch.root, watch.attack) & defenders(v, m)
    x, _ = riposte.features(base.actor.search, v, m)
    risk = predict(model, x)
    move = develop(base, v, m) if still and risk >= 0.5 else None
    return Renewal(still, risk, move)


class Player:
    """One change at the front, at most one more on a repeat. Respect 140 plans."""

    def __init__(self, base, model, mode, follow=True):
        if mode not in ("camp", "develop"):
            raise ValueError("unknown initiative")
        self.base, self.model, self.mode, self.follow = base, model, mode, follow

    def first(self, v, q):
        return q.camp if self.mode == "camp" else develop(self.base, v, q.attack)

    def retry(self, watch, v, m):
        return assess(self.base, self.model, watch, v, m).move

    @torch.no_grad()
    def step(self, own, seat, first, events, pending=None):
        state = pending or State()
        old, post = self.base.step(own, seat, first, events, state.base)
        m = rotate(old, seat)
        if state.base != advance140.State() or post != advance140.State():
            return old, State(post, state.decided)
        if state.watch:
            v = reconstruct(own, seat, first, events)
            retry = state.watch.due(v)
            if retry == m:
                a = self.retry(state.watch, v, m)
                return rotate(a or m, seat), State(post, True)
            return old, State(post, True, state.watch if retry else None)
        if not state.decided and m in front_cover.FRONT:
            v = reconstruct(own, seat, first, events)
            q = front_cover.offer(self.base, self.model, v, m)
            if q:
                a = self.first(v, q)
                w = Watch(v, m, a) if self.follow and a else None
                return rotate(a or m, seat), State(post, True, w)
        return old, State(post, state.decided)


class Persistent(Player):
    """Recheck every retry within the original window, until release or contact."""

    def step(self, own, seat, first, events, pending=None):
        move, state = super().step(own, seat, first, events, pending)
        if (
            pending
            and pending.watch
            and not state.watch
            and pending.base == state.base == advance140.State()
        ):
            watch = pending.watch
            due = watch.due(reconstruct(own, seat, first, events))
            if due and rotate(move, seat) != due:
                return move, State(state.base, True, watch)
        return move, state
