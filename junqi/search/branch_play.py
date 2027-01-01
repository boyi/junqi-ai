"""A single public decision, with the same defence checks for all forecasts."""

from dataclasses import dataclass

import torch

from junqi._engine import coverage_status
from junqi.envs.game import reconstruct, rotate
from junqi.models.branch_value import MODES
from junqi.search import branch_value as policy
from junqi.search.entry_play import Pending, State, windows

p = policy.officer.defence
MARGIN = 0.05


@torch.no_grad()
def margins(models, x, direct):
    """Positive favours changing the current decision, in game points."""
    sign = -1 if direct else 1
    out = {}
    for name in MODES:
        attack, wait = models[name].estimate(x)
        out[name] = sign * (attack - wait)
    # Stress the paired model under two extreme changes in the mine prior.
    # The remaining outcomes retain their conditional weights.
    net = models["paired"]
    features = torch.tensor([x], dtype=torch.float32)
    weights = net.outcomes(features)[0, 1:].softmax(0)
    values = net.values(features)[0]
    gains = sign * (values[:, 0] - values[:, 1])
    out["robust"] = min(float(gains[0]), float(weights @ gains[1:]), out["paired"])
    return out


def horizon(v, old, new):
    """Do not reduce any of the first three publicly defensible rounds."""
    p.check(v)
    if new not in v.actions or old not in v.actions or old == new:
        raise ValueError("expected distinct legal actions")
    d = p.Defence(v)
    if (
        d.guard.forced
        or d.guard.danger
        or d.guard.probes
        or new not in d.guard.allowed
        or new in d.guard.hangs
        or p.blockade.analyze(v, old).can_win
        or (not v.board[old[1]] and windows(v, [old])[old])
        or p.prove(v, d.guard.known)[1]
    ):
        return 0
    for depth in (3, 2, 1):
        if p.holds(d, [new], depth):
            return depth
        status = coverage_status(v.board, d.masks, v.quiet, old, depth, 1_000_000)
        if status is not False:
            return 0
    return 0


@dataclass(frozen=True)
class Decision:
    pair: policy.Pair
    inputs: tuple[float, ...]
    gains: dict[str, float]
    depth: int

    def use(self, mode):
        return self.depth > 0 and self.gains[mode] > MARGIN


def assess(base, models, v, old, pair):
    x = policy.features(base, v, pair)
    gains = margins(models, x, old == pair.attack)
    depth = horizon(v, old, pair.other(old)) if max(gains.values()) > MARGIN else 0
    return Decision(pair, tuple(x), gains, depth)


class Player:
    """Consider exactly the first pair, even if a pending plan vetoes it."""

    def __init__(self, base, models, mode):
        if mode not in (*MODES, "robust"):
            raise ValueError("unknown forecast")
        self.base, self.actor = base, base.actor
        self.models, self.mode = models, mode

    @torch.no_grad()
    def step(self, own, seat, first, h, state=None):
        s = state or Pending()
        raw, post = self.base.step(own, seat, first, h, s.base)
        if s.considered:
            return raw, Pending(post, True)
        old = rotate(raw, seat)
        v = reconstruct(own, seat, first, h)
        pair = policy.propose(self.actor, v, old)
        if not pair:
            return raw, Pending(post)
        if s.base == post == State():
            q = assess(self.base, self.models, v, old, pair)
            if q.use(self.mode):
                return rotate(pair.other(old), seat), Pending(post, True)
        return raw, Pending(post, True)
