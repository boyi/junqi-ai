"""Ask how the opponent and our continuation change if we choose the other move."""

from dataclasses import dataclass
from math import fsum

import torch

from junqi.envs.game import CAMPS
from junqi.models.paired_value import margins, predict, restore
from junqi.search.camp_plan import CampSearch, Review, keep_cycle
from junqi.search.paired_reply import COUNT, FEATURES, Pair, compare
from junqi.search.tree import Search

MODES = ("088S", "088O", "088B", "088C", "088")
HEAD = {"088S": "static", "088O": "one", "088B": "both", "088": "both"}


def feature(r, k):
    return r.features[FEATURES.index(k)]


def progress(route):
    return bool(
        feature(route, "win_contact") and not feature(route, "capture_in_reply")
    )


def interrupts(old, pairs):
    if len(pairs) != COUNT:
        raise ValueError("incomplete comparison")
    if old[1] not in CAMPS:
        return False
    stolen = [
        p for p in pairs if len(p.right.trace) > 1 and p.right.trace[1][2] == old[1]
    ]
    return (
        len(stolen) * 2 >= COUNT
        and any(not feature(p.right, "probe_possible") for p in stolen)
        and sum(progress(p.left) - progress(p.right) for p in pairs) > 0
        and sum(feature(p.left, "points") - feature(p.right, "points") for p in pairs)
        >= 0
    )


@dataclass(frozen=True)
class Assessment(Review):
    pairs: tuple[Pair, ...]
    scores: dict
    interrupt: bool

    def action(self, mode="088"):
        if mode in ("087", "086"):
            return super().action(mode)
        if mode not in MODES:
            raise ValueError("unknown paired policy")
        if mode in ("088C", "088") and self.interrupt:
            return None
        if mode == "088C" or not self.pairs:
            return super().action("086")
        if fsum(margins(self.scores[HEAD[mode]])) <= 0:
            return None
        return self.parent.proposal.selected


class PairedSearch(CampSearch):
    def __init__(self, payload, *, mode="088"):
        parent = dict(payload)
        self.reply_critics = restore(parent.pop("paired088", None))
        super().__init__(parent)
        if mode not in MODES:
            raise ValueError("unknown paired policy")
        self.paired_mode = mode

    @torch.no_grad()
    def review(self, actor, v, old, prior, prepared=None):
        ref = super().review(actor, v, old, prior, prepared)
        d = ref.parent
        if (
            not d
            or d.warning
            or not d.proposal.selected
            or d.proposal.selected != d.proposal.original
        ):
            return Assessment(d, ref.choice, (), {}, False)
        p = d.proposal
        pairs = compare(self, actor, v, old, p.selected, p.target)
        return Assessment(
            d,
            ref.choice,
            pairs,
            predict(self.reply_critics, p.features, pairs),
            interrupts(old, pairs),
        )

    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        scores = Search.refine(self, actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return scores
        old = v.actions[scores.index(max(scores))]
        d = self.review(actor, v, old, prior)
        move = keep_cycle(v, d.action(self.paired_mode) or old)
        return scores if move == old else [float(m == move) for m in v.actions]
