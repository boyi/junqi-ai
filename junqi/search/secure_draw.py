"""A sufficient non-loss certificate for the two remaining quiet plies."""

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.containment import mobility_bounds
from junqi.search.deadline import forecast, select
from junqi.search.endgame import mobile, terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard, after
from junqi.search.safety import choices


def guaranteed(v, guard, m):
    """Every reply must be quiet, and not even a quiet blockade may beat us.

    The most mobile compatible rank at each enemy square (engineer if
    possible) gives a superset of replies. Include attacks on mines and HQ.
    At 69 our own quiet move ends the game before the opponent can act.
    """
    if v.quiet not in (68, 69) or m not in v.actions or v.board[m[1]]:
        return False
    if v.quiet == 69:
        return True
    b = after(guard.possible, *m)
    return not any(b[j] > 0 for _, j in moves(b, 1)) and not analyze(v, m).can_lose


def decide(search, v, old, prior):
    if v.quiet not in (68, 69) or len(v.actions) < 2:
        return old
    ev = Evidence(v.history, stable_sampling=True)
    low, high = mobility_bounds(ev)
    n = mobile(v.board, 0)
    if n > high:
        return select(search, v, old, prior)
    attack = bool(v.board[old[1]])
    if not attack and (n > low - 2 or v.quiet == 69):
        return old
    g = Guard(v, ev)
    if (
        g.forced
        or g.danger
        or g.probes
        or terminal_moves(v, g)[0]
        or prove(v, g.known)[1]
        or analyze(v, old).can_win
    ):
        return old
    if guaranteed(v, g, old):
        return old
    allowed = choices(v, guard=g)
    quiet = [
        m
        for m in v.actions
        if m in allowed and m[1] not in BASES and guaranteed(v, g, m)
    ]
    if not quiet:
        return old
    if attack:
        rows = forecast(search, search.conversion, v, ev, g.known, [old])[old]
        if any(w + d / 2 > 0.40 for _, d, w in rows):
            return old
    weights = dict(zip(v.actions, prior, strict=True))
    return max(quiet, key=weights.__getitem__)


def reconsider(search, v, result, prior):
    old = v.actions[result.index(max(result))]
    new = decide(search, v, old, prior)
    return result if old == new else [float(m == new) for m in v.actions]
