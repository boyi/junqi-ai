"""Development-only guard against extrapolating a first-route model to fallback moves."""

import torch

from junqi.search.intent_plan import IntentSearch
from junqi.search.tree import Search


def select(d):
    if d.warning is None and d.proposal.protected != d.proposal.original:
        return d.proposal.selected
    return d.action()


class RerouteSearch(IntentSearch):
    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        ref = Search.refine(self, actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return ref
        old = v.actions[ref.index(max(ref))]
        d = self.plan(actor, v, old, prior)
        m = select(d) if d else None
        return ref if not m else [float(m == a) for a in v.actions]
