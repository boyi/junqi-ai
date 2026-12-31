"""Check whether declining an offered piece lets it win a second exchange."""

from typing import NamedTuple

from junqi._engine import moves
from junqi.agents.inference import probabilities
from junqi.envs.game import rotate
from junqi.search.ambush import decide
from junqi.search.evidence import combat
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.recall import survey
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation


class Warning(NamedTuple):
    reason: str
    rank: int
    reply: tuple[int, int] | None


def refutation(actor, v, old, move):
    check(v)
    i, j = old
    if (
        old not in v.actions
        or move not in v.actions
        or v.board[j] != -13
        or not v.moved[j]
    ):
        raise ValueError("expected an attack on a moved unknown")
    ranks = sorted(Defence(v).guard.known[j], reverse=True)
    if move[1] != j:
        # Even if the officer reaches a camp, the offered piece can continue.
        # Include the roads through the square the officer has just vacated.
        board = after(list(v.board), *move)
        for r in ranks:
            board[j] = -r
            for a, b in moves(board, 1):
                if a != j or board[b] not in (1, 7, 8, 9, 12):
                    continue
                if combat(r, board[b]) in (1, 4):
                    return Warning("raid", r, (a, b))
        return
    if not 2 <= v.board[move[0]] < v.board[i] <= 9:
        raise ValueError("expected a cheaper attacker")
    # Against a strictly stronger officer all these mobilities are identical.
    # Only the public prefix, not the sampled board, is passed to 061.
    high = [r for r in ranks if v.board[i] < r <= 9]
    if not high:
        return
    r = high[0]
    samples = survey(v, j, [r])
    if not samples:
        return Warning("unverified", r, None)
    army, s = samples[0]
    s.move(move)
    if s.prefix[-1][3] != 2:
        raise ValueError("inconsistent combat")
    if s.game.is_terminal():
        return
    replies = [rotate(m, 1) for m in s.decision().actions if rotate(m, 1)[0] == j]
    if (j, i) in replies:
        return Warning("take", r, (j, i))
    for reply in sorted(replies):
        sim = Simulation(army, v.history)
        sim.move(move)
        sim.move(rotate(reply, 1))
        if sim.game.is_terminal() or sim.prefix[-1][3] not in (0, 1):
            continue
        u = sim.decision()
        chase = (i, reply[1])
        if chase in u.actions:
            p = probabilities(actor, u)
            if u.actions[p.index(max(p))] == chase:
                return Warning("chase", r, reply)


def guarded(actor, nets, v, used):
    """Spend the one reconsideration even on a veto. Then resume 061."""
    old, pick = decide(actor, nets, v, used, "joint")
    reason = refutation(actor, v, old, pick.move) if pick else None
    return (old if reason or not pick else pick.move), used or bool(pick), reason
