"""Ask whether the planned probe still makes sense after the opponent replies."""

from dataclasses import dataclass

import torch

from junqi._engine import moves
from junqi.models.clearance_value import NAMES as BASE
from junqi.models.intent_value import estimate, restore
from junqi.search.access import offers
from junqi.search.clearance_plan import ClearanceSearch, Plan
from junqi.search.intent import NAMES, Forecast, forecast, reaction
from junqi.search.tree import Search


def caution(net, v, known, plan, pred):
    stage = plan.protected
    b, reply = reaction(net, v, stage)
    x = dict(zip(NAMES, pred.features, strict=True))
    # An enemy hitting our engineer removes it even on a trade.
    if (
        reply
        and plan.features[BASE.index("last")]
        and b[max(reply, key=reply.get)[1]] == 1
    ):
        return "last_engineer"
    if (
        x["old_hq"]
        and x["danger"] > x["follow"]
        and not any(j in (1, 3) and 12 in known.get(j, ()) for _, j in moves(b, 0))
    ):
        return "flag_race"
    return None


@dataclass(frozen=True)
class Decision:
    proposal: Plan
    forecast: Forecast | None
    probabilities: tuple[float, ...] | None
    gain: float | None
    warning: str | None

    def action(self, mode="085"):
        if mode not in ("084", "085G", "085L", "085"):
            raise ValueError("unknown intent mode")
        if mode in ("085", "085G") and self.warning:
            return None
        if mode in ("085", "085L") and (self.gain is None or self.gain <= 0):
            return None
        return self.proposal.selected


class IntentSearch(ClearanceSearch):
    def __init__(self, payload, *, mode="085"):
        parent = dict(payload)
        self.models = restore(parent.pop("intent085", None))
        super().__init__(parent)
        if mode not in ("085G", "085L", "085"):
            raise ValueError("invalid evaluation mode")
        self.mode = mode

    @torch.no_grad()
    def plan(self, actor, v, old, prior, prepared=None):
        prepared = offers(v, old) if prepared is None else prepared
        if not prepared:
            return None
        prop = super().evaluate(v, old, prior, prepared)
        if prop is None:
            return None
        if not prop.selected:
            return Decision(prop, None, None, None, None)
        pred = forecast(self, actor, v, prepared, old, prop.selected, prop.target)
        x = torch.tensor([prop.features + pred.features], dtype=torch.float32)
        probs, score = estimate(self.models, x)
        warning = caution(self.reaction, v, prepared[1].known, prop, pred)
        return Decision(prop, pred, tuple(probs[0].tolist()), score.item(), warning)

    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        ref = Search.refine(self, actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return ref
        d = self.plan(actor, v, v.actions[ref.index(max(ref))], prior)
        chosen = d.action(self.mode) if d else None
        return ref if not chosen else [float(m == chosen) for m in v.actions]
