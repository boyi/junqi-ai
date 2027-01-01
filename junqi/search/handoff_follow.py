"""Reconsider the vacated line once, after the opponent's actual public reply."""

from dataclasses import dataclass

import torch

from junqi.envs.game import View, reconstruct, rotate
from junqi.search import advance140, handoff, paired_reserve, pursuit
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard
from junqi.search.paired_reply import check


@dataclass(frozen=True)
class Pending:
    root: View
    offer: handoff.Offer


def opportunity(v, q, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal second move")
    target = q.old[1]
    if v.history[-1][1] == target:
        return "depart", None
    follow = [m for m in v.actions if m[0] in q.officers and m[1] == target]
    if not follow:
        return "blocked", None
    if old in follow:
        return "follow", None
    if v.board[old[1]]:
        return "other_attack", None
    g = Guard(v, Evidence(v.history))
    if g.danger or g.probes or g.forced:
        return "urgent", None
    held = pursuit.screen(v, old, follow, require_three=True)
    if not held:
        return "unsafe", None
    return "quiet", min(held, key=lambda m: (-v.board[m[0]], m))


def wins(base, v, m):
    """Immediate outright wins under the observed reply, before counterattacks."""
    check(v)
    e = Evidence(v.history)
    boards = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=16743)
    if len(boards) != 12:
        raise ValueError("missing draws")
    return sum(combat(v.board[m[0]], -b[e.at[m[1]]]) == 1 for b in boards)


class Finish(handoff.Player):
    def commit(self, v, q):
        return Pending(v, q)

    @torch.no_grad()
    def step(self, own, seat, first, events, pending=None):
        if not isinstance(pending, Pending):
            return super().step(own, seat, first, events, pending)
        q = pending.offer
        if (
            len(events) != len(pending.root.history) + 2
            or reconstruct(own, seat, first, events[:-2]) != pending.root
            or handoff.offer(pending.root, q.old) != q
            or rotate(events[-2][1:3], seat) != q.move
            or events[-2][3]
        ):
            raise ValueError("stale handoff")
        done = handoff.State(decided=True)
        move, post = super().step(own, seat, first, events, done)
        if post.base == advance140.State():
            v = reconstruct(own, seat, first, events)
            _, m = opportunity(v, q, rotate(move, seat))
            if m and wins(self.base, v, m) >= 6:
                move = rotate(m, seat)
        return move, post
