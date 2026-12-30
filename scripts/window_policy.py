"""Offline 089, preserving public flag and survival opportunities of 061."""

import torch

from junqi.search.camp_plan import keep_cycle
from junqi.search.flag_window import windows
from junqi.search.paired_plan import PairedSearch
from junqi.search.rescue import Defence
from junqi.search.tree import Search
from scripts.paired_cover import cover


def reasons(v, old, d):
    m = d.action()
    if not d.pairs or not m or m == old:
        return ()
    hits = windows(v, (old, m))
    why = []
    if hits[old] - hits[m]:
        why.append("flag")
    safe = Defence(v).check([old, m], 2, True)
    if old in safe and m not in safe:
        why.append("defend")
    if cover(old, d.pairs):
        why.append("camp")
    return tuple(why)


class WindowSearch(PairedSearch):
    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        scores = Search.refine(self, actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return scores
        old = v.actions[scores.index(max(scores))]
        d = self.review(actor, v, old, prior)
        m = keep_cycle(v, old if reasons(v, old, d) else d.action() or old)
        return scores if m == old else [float(h == m) for h in v.actions]
