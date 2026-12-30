"""Post-trial check for a second loss to the same mobile defender."""

from typing import NamedTuple

from junqi.envs.game import reconstruct, rotate
from junqi.search import counter, recall, shield_contact
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation


class FollowUp(NamedTuple):
    rank: int
    reply: tuple[int, int]
    chase: bool


def refute(actor, v, old, pick, state=counter.EMPTY):
    """Find a compatible superior rank taking both pieces, or drawing a pursuit.

    Only the mobile defender's own immediate attacks on the original officer
    and quiet steps followed by that officer's attack are considered. A miss
    is inconclusive. No access to the real layout or future transcript.
    """
    check(v)
    i, j = old
    a, b = pick
    if (
        old not in v.actions
        or pick not in v.actions
        or not (
            j == b
            and v.board[j] == -13
            and v.moved[j]
            and 2 <= v.board[a] < v.board[i] <= 9
        )
    ):
        raise ValueError("expected two legal attacks on the same moved unknown")
    ranks = [r for r in Defence(v).guard.known[j] if v.board[i] < r <= 9]
    if not ranks:
        return
    rank = max(ranks)
    samples = recall.survey(v, j, [rank])
    if not samples:
        return
    # For one fixed rank, the defender's non-rail-turning movement and
    # our post-reply observation are identical across compatible worlds.
    board, s = samples[0]
    s.move(pick)
    if s.prefix[-1][3] != 2 or s.game.is_terminal():
        return
    replies = sorted(rotate(m, 1) for m in s.decision().actions if rotate(m, 1)[0] == j)
    if (j, i) in replies:
        s.move(rotate((j, i), 1))
        if s.prefix[-1][3] == 1:
            return FollowUp(rank, (j, i), False)
    for _, dst in replies:
        if v.board[dst] and dst != a:
            continue
        line = Simulation(board, v.history)
        line.move(pick)
        line.move(rotate((j, dst), 1))
        if line.game.is_terminal():
            continue
        u = line.decision()
        if (i, dst) not in u.actions:
            continue
        _, q, _ = recall.decide(actor, u, state)
        if q.move == (i, dst):
            line.move(q.move)
            if line.prefix[-1][3] == 2:
                return FollowUp(rank, (j, dst), True)


def decide(actor, nets, v, state=counter.EMPTY):
    ref, q, pick = shield_contact.decide(actor, nets, v, state)
    if (
        pick
        and q.move[1] == ref.move[1]
        and refute(actor, v, ref.move, q.move, q.state)
    ):
        return ref, ref, None
    return ref, q, pick


class ReplyPlayer(shield_contact.ContactPlayer):
    def step(self, own, side, first, events, state=counter.EMPTY):
        v = reconstruct(own, side, first, events)
        _, q, _ = decide(self.actor, self.nets, v, state)
        return rotate(q.move, side), q.state
