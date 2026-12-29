"""Optional contact forecast and paired policy improvement for a frozen 061."""

from math import isfinite

import torch

from junqi.models.access import encode
from junqi.models.access_return import WIDTH, accept, features, networks, predict
from junqi.models.shield import restore
from junqi.search.access import offers
from junqi.search.access_choice import replayed, select
from junqi.search.mine_choice import PARENT
from junqi.search.tree import Search


def unpack(data):
    if not isinstance(data, dict) or data.keys() != {"shield", "forecast", "gain"}:
        raise ValueError("bad access configuration")
    w = data["gain"]
    if w is not None and (
        not isinstance(w, list)
        or len(w) != WIDTH
        or any(type(z) is not float or not isfinite(z) or abs(z) > 10 for z in w)
    ):
        raise ValueError("bad advantage weights")
    return (
        restore(data["shield"]),
        networks(data["forecast"]),
        None if w is None else tuple(w),
    )


def comparison(net, nets, v, old, prior, prepared=None):
    prepared = offers(v, old) if prepared is None else prepared
    if not prepared:
        return None
    _, g, cells, raw, safe = prepared
    if not safe:
        return None
    order = dict(zip(v.actions, prior, strict=True))
    paths = {j: max(ms, key=order.__getitem__) for j, ms in safe.items()}
    j = select(paths, order)
    alt = paths[j]
    if replayed(v, alt):
        return None
    x = encode(net, v, old, g, cells, raw, prior)[j]
    probs = predict(nets, x)
    z = features(x, probs, alt[1] == j, v.board[alt[0]], order[alt])
    return j, alt, probs, z


class SupportSearch(Search):
    def __init__(self, payload):
        if payload.keys() != PARENT | {"support082"} or payload["kind"] != "endgame":
            raise ValueError("expected 061 support parent")
        super().__init__(payload)
        self.layout_net, self.forecasts, self.gain = unpack(payload["support082"])

    @torch.no_grad()
    def refine(self, actor, v, prior, *, allow_rescue=True):
        result = super().refine(actor, v, prior, allow_rescue=allow_rescue)
        if not allow_rescue:
            return result
        old = v.actions[result.index(max(result))]
        proposal = comparison(self.layout_net, self.forecasts, v, old, prior)
        if proposal is not None:
            _, alt, p, z = proposal
            if accept(self.gain, p, z):
                return [float(m == alt) for m in v.actions]
        return result
