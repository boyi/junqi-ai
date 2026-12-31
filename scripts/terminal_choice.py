"""Paired terminal estimates at the first independent return, from one private view."""

from dataclasses import dataclass
from math import fsum

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import reconstruct, rotate
from junqi.search.paired_reply import check
from junqi.training.branches import finish
from scripts import return_plan as plan
from scripts.check_draws import choose

SEEDS = (13001, 13002)
MODES = ("fast", "reply", "mean", "agree")


@dataclass(frozen=True)
class Ballot:
    # One row per army: original and alternative, first fast then with search.
    rows: tuple[tuple[float, float, float, float], ...]

    def __post_init__(self):
        if self.rows and (
            len(self.rows) != len(SEEDS) * plan.DRAWS
            or any(
                len(r) != 4 or any(x not in (0, 0.5, 1) for x in r) for r in self.rows
            )
        ):
            raise ValueError("invalid matched scores")

    def gains(self):
        return tuple((b - a, d - c) for a, b, c, d in self.rows)

    def margins(self):
        gains = self.gains()
        fast = fsum(a for a, _ in gains)
        reply = fsum(b for _, b in gains)
        first = fsum(a + b for a, b in gains[: plan.DRAWS])
        return fast, reply, first, fast + reply - first

    def accept(self, mode="agree"):
        a, b, c, d = self.margins()
        if mode == "agree":
            return min(a, b, c, d) > 0
        if mode == "mean":
            return a + b > 0
        if mode in ("fast", "reply"):
            return (a if mode == "fast" else b) > 0
        raise ValueError("unknown terminal rule")


class Replies:
    """Within one root, identical private histories must have identical responses."""

    def __init__(self, player, own, side, first, events, post):
        self.player, self.own, self.side = player, own, side
        self.first, self.events, self.post = first, events, post
        self.opposing = {}
        self.follow = {}

    def search(self, sim):
        # Each simulation begins immediately after our quiet proposal.
        state = self.post
        while not sim.game.is_terminal():
            opp = sim.decision()
            check(opp)
            if opp not in self.opposing:
                self.opposing[opp] = choose(self.player.actor, opp)
            sim.move(self.opposing[opp])
            if sim.game.is_terminal():
                return
            v = sim.decision()
            check(v)
            if v not in self.follow:
                suffix = list(map(reverse, sim.prefix)) if self.side else sim.prefix
                h = [*self.events, *suffix]
                if reconstruct(self.own, self.side, self.first, h) != v:
                    raise ValueError("private continuation changed")
                m, next_state = self.player.step(
                    self.own, self.side, self.first, h, state
                )
                self.follow[v] = rotate(m, self.side), next_state
            move, state = self.follow[v]
            sim.move(move)
            # An outstanding plan must run through its next own decision.
            if not plan.blocked(state, len(v.history) + 2):
                return


@torch.no_grad()
def evaluate(rule, own, side, first, events, post, *, seeds=SEEDS, record=None):
    v = reconstruct(own, side, first, events)
    check(v)
    o = rule.offer
    if (
        o is None
        or o.late
        or o.ply != len(events) + 1
        or plan.blocked(post, len(events))
    ):
        raise ValueError("expected a current independent offer")
    if len(seeds) != 2 or seeds[0] == seeds[1]:
        raise ValueError("need two different sampling seeds")
    base = rule.base if rule.head is None else rule.base.base
    try:
        batches = [plan.armies(base, v, seed=seed) for seed in seeds]
    except (ValueError, ArithmeticError):
        return Ballot(())
    if any(len(b) != plan.DRAWS for b in batches):
        raise ValueError("incomplete sampling")
    replies = Replies(rule.fresh(), own, side, first, events, post)
    rows = []
    for boards in batches:
        raw, searched = [list(plan.starts(v, o.old, o.new, boards)) for _ in range(2)]
        for sim in searched:
            replies.search(sim)
        # Both arms use the frozen network directly for the remaining game.
        scores = finish(base.actor, raw + searched)
        n = len(raw)
        for k, board in enumerate(boards):
            j = 2 * k
            quartet = (*scores[j : j + 2], *scores[n + j : n + j + 2])
            rows.append(quartet)
            if record is not None:
                paths = tuple(
                    s.prefix for s in (raw[j], raw[j + 1], searched[j], searched[j + 1])
                )
                record(board, paths, quartet)
    return Ballot(tuple(rows))


class Trial:
    """At most one terminal comparison. Continue the real player after the fork."""

    def __init__(self, base, head=None, mode="agree", *, record=None):
        if mode not in MODES:
            raise ValueError("unknown terminal rule")
        self.rule = plan.Trial(base, "early", head)
        self.actor, self.mode = base.actor, mode
        self.ballot = None
        self.record = record

    @torch.no_grad()
    def step(self, own, side, first, events, state=None):
        move, post = self.rule.step(own, side, first, events, state)
        o = self.rule.offer
        if o is not None and self.ballot is None:
            if rotate(move, side) != o.new:
                raise ValueError("alternative not proposed")
            self.ballot = evaluate(
                self.rule, own, side, first, events, post, record=self.record
            )
            if not self.ballot.accept(self.mode):
                move = rotate(o.old, side)
        return move, post
