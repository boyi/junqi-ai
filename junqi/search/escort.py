"""Keep a reply to an engineer entering an empty square beside our flag."""

import torch

from junqi._engine import moves
from junqi.models.access_return import accept
from junqi.search.access import offers
from junqi.search.guard import after, entrances
from junqi.search.support import SupportSearch, comparison
from junqi.search.tree import Search


def uncovered(board, known, target):
    """Which possible railway incursions would have no immediate recapture?

    Any friendly attacker can at least trade with an engineer. Use only public
    occupancy and possible ranks. Treat the remote target as a blocker, never
    as the invader that would still be there after our probe.
    """
    entry = entrances(board.index(12))
    threats = set()
    for i, d in moves(board, 1):
        if d in entry and not board[d] and i != target and 1 in known[i]:
            reply = after(board, i, d)
            if not any(j == d for _, j in moves(reply, 0)):
                threats.add((i, d))
    return threats


def strips_cover(guard, old, alt, target):
    """Veto the plan if every planned probe removes a reply to an incursion.

    Project the probe by vacating its origin. Keep the target occupied as in
    a lost probe. No assumption that the opponent will actually pass a turn.
    """
    b = guard.possible
    reference = uncovered(after(b, *old), guard.known, target)
    if alt[1] == target:
        stage = b
        probes = [alt[0]]
    else:
        stage = after(b, *alt)
        if uncovered(stage, guard.known, target) - reference:
            return True
        probes = [i for i, j in moves(stage, 0) if j == target and stage[i] == 1]
    if not probes:
        raise ValueError("no engineer for proposed target")
    for i in probes:
        projected = stage.copy()
        projected[i] = 0
        if not uncovered(projected, guard.known, target) - reference:
            return False
    return True


class EscortSearch(SupportSearch):
    """Separate, post-review diagnostic. Leave both frozen 082 actors intact."""

    def __init__(self, payload):
        super().__init__(payload)
        if self.gain is None:
            raise ValueError("expected paired weights")

    def proposal(self, v, old, prior, prepared=None):
        checked = offers(v, old) if prepared is None else prepared
        if checked is None:
            return None
        choice = comparison(self.layout_net, self.forecasts, v, old, prior, checked)
        if choice is not None:
            j, m, p, z = choice
            if accept(self.gain, p, z) and not strips_cover(checked[1], old, m, j):
                return choice
        return None

    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        result = Search.refine(self, actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return result
        choice = self.proposal(v, v.actions[result.index(max(result))], prior)
        if choice is None:
            return result
        return [float(m == choice[1]) for m in v.actions]
