"""Consider who reaches the camp first and whether a planned probe will happen."""

from dataclasses import dataclass

import torch

from junqi.envs.game import CAMPS
from junqi.models.camp_value import predict, restore
from junqi.search.access import offers
from junqi.search.camp_reply import PLAN, Tree, project
from junqi.search.endgame import mobile
from junqi.search.intent import NAMES
from junqi.search.matched_plan import Comparison, MatchedSearch
from junqi.search.rescue import Defence
from junqi.search.tree import Search

MODES = ("087C", "087G", "087P", "087V", "087")


def keep_cycle(v, m):
    """Do not break an established camp shuttle when it is the only certified defence."""
    i, j = m
    if (
        not 48 <= v.quiet < 69
        or i not in CAMPS
        or j in CAMPS
        or v.board[j]
        or len(v.history) < 4
        or mobile(v.board, 0) != 1
    ):
        return m
    last = v.history[-2][1:3]
    back = v.history[-4][1:3]
    if last[1] != i or back != last[::-1] or back[1] not in CAMPS:
        return m
    proof = Defence(v)
    if proof.guard.wins or proof.check(v.actions, 1, True) != {back}:
        return m
    return back


@dataclass(frozen=True)
class Choice:
    tree: Tree
    replies: tuple[float, ...]
    phases: tuple[float, ...]
    gains: tuple[float, ...]
    follow: float

    def reason(self, mode="087"):
        if mode not in MODES:
            raise ValueError("unknown camp strategy")
        x = dict(zip(PLAN, self.tree.plan, strict=True))
        if x["old_camp"] and x["contestable"]:
            if mode == "087G" and x["back_to_old"] > self.follow:
                return "repeat"
            if mode in ("087", "087P") and self.phases[2] > self.phases[1]:
                return "camp"
        if mode in ("087", "087V") and max(self.gains) <= 0:
            return "gain"
        return None


@dataclass(frozen=True)
class Review:
    parent: Comparison | None
    choice: Choice | None

    def action(self, mode="087"):
        if mode in ("085", "086"):
            return self.parent.action(mode) if self.parent else None
        if mode not in MODES:
            raise ValueError("unknown camp strategy")
        if self.choice and self.choice.reason(mode):
            return None
        return self.action("086")


class CampSearch(MatchedSearch):
    def __init__(self, payload, *, mode="087"):
        parent = dict(payload)
        self.camp_models = restore(parent.pop("camp087", None))
        super().__init__(parent)
        if mode not in MODES:
            raise ValueError("unknown camp strategy")
        self.camp_mode = mode

    @torch.no_grad()
    def review(self, actor, v, old, prior, prepared=None):
        prepared = offers(v, old) if prepared is None else prepared
        if not prepared or not prepared[-1]:
            return Review(None, None)
        d = super().plan(actor, v, old, prior, prepared)
        if not d or not d.action() or d.action() != d.proposal.original:
            return Review(d, None)
        tree = project(
            self, v, old, d.action(), d.proposal.target, d.forecast, prepared
        )
        replies, phases, gains = predict(
            self.camp_models, d.proposal.features, d.forecast, tree
        )
        return Review(
            d,
            Choice(
                tree, replies, phases, gains, d.forecast.features[NAMES.index("follow")]
            ),
        )

    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        scores = Search.refine(self, actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return scores
        old = v.actions[scores.index(max(scores))]
        stage = self.review(actor, v, old, prior).action(self.camp_mode)
        selected = keep_cycle(v, stage or old)
        if selected == old:
            return scores
        return [float(m == selected) for m in v.actions]
