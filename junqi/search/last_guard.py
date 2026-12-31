"""111B. Keep the last defender where it can cover every plausible rank."""

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct, rotate
from junqi.search import flank, intruder, tempo
from junqi.search.endgame import mobile
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import token_support


def threatened(v, d, move, cell):
    """Only assume the last mover's rank. Don't condition on its actual identity."""
    evidence = Evidence(v.history)
    token = evidence.at[cell]
    masks = d.masks
    try:
        for rank in sorted(d.guard.known[cell]):
            evidence.options[token] = {rank}
            support = token_support(evidence)
            d.masks = masks.copy()
            for j, t in evidence.at.items():
                d.masks[j] = sum(1 << r for r in support[t])
            if d.check([move], 3, False):
                return True
    finally:
        d.masks = masks
    return False


def rescue(actor, v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposal")
    if flank.eligible(v) and not v.board[old[1]] and mobile(v.board, 0) == 1:
        d = Defence(v)
        if d.check([old], 2, True) and not d.check([old], 3, True):
            cell = v.history[-1][2]
            pool = sorted(choices(v, guard=d.guard) - d.guard.hangs - {old})
            held = d.check(pool, 3, True)
            if held and threatened(v, d, old, cell):
                m = intruder.select(actor, v, held)
                token = Evidence(v.history).at[cell]
                ranks = tuple(sorted(d.guard.known[cell]))
                # All plausible ranks are covered. Pass them all to the
                # continuation, including those that didn't threaten the flag.
                return flank.Decision(m, flank.Pledge(v, m, token, ranks, 2))
    return flank.rescue(actor, v, old)


def decide(actor, v, old, pending=None, *, renew=False):
    if pending is not None:
        q = flank.decide(actor, v, old, pending)
        if (
            renew
            and isinstance(pending, flank.Pledge)
            and pending.remaining == 1
            and q.move == old
        ):
            # The last reply is also a possible start of a new defence.
            # Every fresh rescue protects this move unconditionally.
            return flank.rescue(actor, v, old)
        return q
    q = tempo.decide(actor, v, old)
    if q.pending:
        return flank.Decision(q.move, q.pending)
    return rescue(actor, v, q.move)


class LastGuardPlayer(flank.FlankPlayer):
    def __init__(self, path, *, renew=False):
        super().__init__(path)
        self.renew = renew

    def step(self, own, side, first, events, pending=None):
        v = reconstruct(own, side, first, events)
        p = probabilities(self.actor, v)
        q = decide(self.actor, v, v.actions[p.index(max(p))], pending, renew=self.renew)
        return rotate(q.move, side), q.pending
