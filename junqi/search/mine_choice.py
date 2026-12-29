"""Optional final action check on the exact feature set of the 061 parent."""

from math import isfinite

import torch

from junqi.models.mine_calibration import WIDTH, risk
from junqi.models.shield import restore
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.mine_risk import alternative, engineers, estimates, potential
from junqi.search.tree import Search

PARENT = frozenset(
    [
        "kind",
        "actor",
        "value",
        "value_epoch",
        "ranks",
        "ranks_epoch",
        "flag_route",
        "intercept",
        "coverage",
        "tracks",
        "use_trace",
        "tracks_epoch",
        "raid",
        "contain",
        "exchange037",
        "strength037",
        "counter039",
        "stable050",
        "keep_mobile054",
        "army053",
        "leaf051",
        "cover049",
        "contact048",
        "outcome047",
        "posterior046",
        "replies045",
        "advantage044",
        "margin044",
        "extend040",
        "commit036",
        "rescue036",
        "verify035",
        "opportunity058",
        "replace058",
        "protect058",
        "pursuit059",
        "extend059",
        "arsenal060",
        "engagement061",
    ]
)


def read_config(config):
    if not isinstance(config, dict) or config.keys() != {
        "shield",
        "weights",
        "threshold",
    }:
        raise ValueError("bad mine configuration")
    t = config["threshold"]
    w = config["weights"]
    if type(t) is not float or not 0 < t < 1:
        raise ValueError("bad mine threshold")
    if w is not None and (
        not isinstance(w, list)
        or len(w) != WIDTH
        or any(type(x) is not float or not isfinite(x) or abs(x) > 100 for x in w)
    ):
        raise ValueError("bad mine weights")
    return restore(config["shield"]), None if w is None else tuple(w), t


class MineSearch(Search):
    def __init__(self, payload):
        if payload.keys() != PARENT | {"mine_risk081"} or payload["kind"] != "endgame":
            raise ValueError("mine check requires a 061 parent")
        super().__init__(payload)
        self.mine_net, self.mine_weights, self.mine_threshold = read_config(
            payload["mine_risk081"]
        )

    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        result = super().refine(actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return result
        old = v.actions[result.index(max(result))]
        j = old[1]
        if not potential(v, old) or not engineers(v, j):
            return result
        ev = Evidence(v.history, stable_sampling=True)
        guard = Guard(v, ev)
        alt = alternative(actor, v, old, guard)
        if alt is None:
            return result
        prob = estimates(self, self.mine_net, v, ev, guard)[j]
        p = (
            prob[1]
            if self.mine_weights is None
            else risk(self.mine_weights, prob, j, len(v.history))
        )
        if p < self.mine_threshold:
            return result
        return [float(m == alt) for m in v.actions]
