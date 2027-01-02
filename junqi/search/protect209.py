"""Decline a learned override that gives up an immediately unanswerable take."""

from junqi.envs.game import rotate
from junqi.models.battle202 import threats
from junqi.search import delta209
from junqi.search.evidence import Evidence, combat
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def free_take(v, old):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal incumbent")
    i, j = old
    if v.board[j] != -13 or not 2 <= v.board[i] <= 9:
        return False
    known = supported(Evidence(v.history))
    if any(combat(v.board[i], r) != 1 for r in known[j]):
        return False
    # Only test existence. Overestimating possible replies makes the proof stricter.
    possible = {t: dict.fromkeys(ranks, 1.0) for t, ranks in known.items()}
    return not threats(v.board, i, j, possible)


class Protected:
    """Spend the one proposal even if vetoed, then continue the incumbent plan."""

    def __init__(self, base, nets, *, confirm=False):
        self.trial = delta209.Player(base, nets, confirm=confirm)
        self.vetoed = False

    def step(self, own, seat, first, h, pending=None):
        before = self.trial.change
        m, post = self.trial.step(own, seat, first, h, pending)
        if before is None and self.trial.change is not None:
            _, old, offer = self.trial.change
            if not offer.attack and free_take(post.root, old):
                self.vetoed = True
                # The trial stored the exact original post-state before replacing m.
                return rotate(old, seat), post.base
        return m, post
