"""Try an opening with a durable route, without spending an isolated last engineer."""

from dataclasses import dataclass

import torch

from junqi.envs.game import BASES
from junqi.models.access import encode
from junqi.models.access_return import advantage, features
from junqi.models.formation import restore_into
from junqi.models.reaction import Reaction
from junqi.search.access import offers
from junqi.search.access_choice import replayed
from junqi.search.corridor import Outlook, assess
from junqi.search.escort import strips_cover
from junqi.search.support import SupportSearch, comparison
from junqi.search.tree import Search


@dataclass(frozen=True)
class Proposal:
    target: int
    route: tuple[int, int]
    prob: list[float]
    gain: float
    attempts: tuple[tuple[tuple[int, int], Outlook | None], ...]
    selected: tuple[int, int] | None


def suitable(x, last):
    return x is not None and x.floor >= 2 / 3 and (not last or x.stranded < 0.50)


class TimingSearch(SupportSearch):
    def __init__(self, payload):
        parent = dict(payload)
        state = parent.pop("reaction083", None)
        super().__init__(parent)
        if self.gain is None:
            raise ValueError("expected paired gain model")
        self.reaction = restore_into(Reaction(), state)

    @torch.no_grad()
    def evaluate(self, v, old, prior, prepared=None):
        prepared = offers(v, old) if prepared is None else prepared
        if prepared is None:
            return None
        ref = comparison(self.layout_net, self.forecasts, v, old, prior, prepared)
        if ref is None:
            return None
        j, m, prob, z = ref
        gain = advantage(self.gain, z)
        # Same initial pool as 082Q. z[3] scales the mine posterior to [-1,1].
        if z[1] or z[3] < 0.50 or gain <= 0:
            return None
        _, g, cells, raw, safe = prepared
        last = sum(r == 1 and i not in BASES for i, r in enumerate(v.board)) == 1
        order = dict(zip(v.actions, prior, strict=True))
        x = None
        tried = []
        selected = None
        for alt in sorted(safe[j], key=order.__getitem__, reverse=True):
            if alt != m:
                if replayed(v, alt):
                    continue
                if x is None:
                    x = encode(self.layout_net, v, old, g, cells, raw, prior)[j]
                other = features(x, prob, False, v.board[alt[0]], order[alt])
                if advantage(self.gain, other) <= 0:
                    continue
            forecast = None
            if not strips_cover(g, old, alt, j):
                forecast = assess(self.reaction, v, g.known, alt, j)
            tried.append((alt, forecast))
            if suitable(forecast, last):
                selected = alt
                break
        return Proposal(j, m, prob, gain, tuple(tried), selected)

    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        dist = Search.refine(self, actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return dist
        proposal = self.evaluate(v, v.actions[dist.index(max(dist))], prior)
        if proposal is None or proposal.selected is None:
            return dist
        return [float(m == proposal.selected) for m in v.actions]
