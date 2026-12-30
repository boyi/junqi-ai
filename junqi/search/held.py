"""Secondary 093 experiment. Reject a neural override without a short defence."""

from junqi.agents.inference import probabilities
from junqi.envs.game import reconstruct, rotate
from junqi.search.after_score import ValuePlayer, plans
from junqi.search.rescue import Defence


def allowed(v, move, detail):
    # Keep 092 and its own tactical checks frozen in both arms.
    return detail == "secure" or bool(Defence(v).check([move], 3, True))


class HeldPlayer(ValuePlayer):
    """Require a defence against three enemy turns for the new value decisions."""

    def distribution(self, own, side, first, events):
        v = reconstruct(own, side, first, events)
        prior = probabilities(self.actor, v)
        old = v.actions[prior.index(max(prior))]
        move, detail = plans(self.actor, v, old, {"value": self.nets})["value"]
        if move != old and allowed(v, move, detail):
            prior = [float(m == move) for m in v.actions]
        return dict(zip((rotate(m, side) for m in v.actions), prior, strict=True))
