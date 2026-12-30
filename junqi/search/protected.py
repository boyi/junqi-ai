"""Offline 092. Require a robust capture before comparing sampled outcomes."""

from copy import copy

from junqi._engine import moves
from junqi.agents.inference import Player, probabilities
from junqi.envs.game import reconstruct, rotate
from junqi.search.conversion import forecasts, pick
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def capture_safe(v, action):
    """Can we always remove this piece, without being recaptured on the next ply?

    A mutual removal on contact counts as an exchange. If we survive, condition
    on that outcome before testing enemy replies. The dead target still uses
    a rank slot. Other hidden pieces affect a reply's geometry only by occupying
    squares, so each supported source/rank can be tested separately.
    """
    check(v)
    i, j = action
    if action not in v.actions or v.board[j] != -13:
        raise ValueError("expected a legal attack on a hidden piece")
    ev = Evidence(v.history)
    ranks = supported(ev)[j]
    outcomes = {r: combat(v.board[i], r) for r in ranks}
    if not set(outcomes.values()) <= {1, 3}:
        return False
    beaten = {r for r, result in outcomes.items() if result == 1}
    if not beaten:
        return True
    branch = copy(ev)
    branch.options = {**ev.options, ev.at[j]: beaten}
    board = after(list(v.board), i, j)
    for src, options in supported(branch).items():
        if src == j:
            continue
        for r in options:
            if r > 10 or combat(r, v.board[i]) == 2:
                continue
            trial = board.copy()
            trial[src] = -r
            if (src, j) in moves(trial, 1):
                return False
    return True


def reports(actor, v, old):
    return forecasts(actor, v, old, screen=capture_safe)


def select(old, rows, *, press=False):
    """Try an immediate blockade first. Optionally consider a delayed win."""
    if any(q.failed for pair in rows for q in pair):
        raise ValueError("sample contradicts the capture certificate")
    action = pick(old, rows)
    if action != old or not press:
        return action
    choices = []
    for a, b in rows:
        x = a.new_score - a.old_score
        y = b.new_score - b.old_score
        if min(x, y) <= 0 or x + y < 0.25 or min(a.new_score, b.new_score) < 0.75:
            continue
        choices.append((-(x + y), -min(x, y), a.move))
    return min(choices)[-1] if choices else old


def refine(actor, v, base, *, press=False):
    old = v.actions[base.index(max(base))]
    new = select(old, reports(actor, v, old), press=press)
    if new == old:
        return base
    return [float(m == new) for m in v.actions]


class ProtectedPlayer(Player):
    """Frozen 061 with protected conversion. Inputs are private and public data only."""

    def __init__(self, path, *, press=False):
        super().__init__(path)
        self.press = press

    def distribution(self, own, side, first, events):
        v = reconstruct(own, side, first, events)
        base = probabilities(self.actor, v)
        scores = refine(self.actor, v, base, press=self.press)
        return dict(zip((rotate(m, side) for m in v.actions), scores, strict=True))
