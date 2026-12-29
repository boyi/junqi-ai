"""Compare a move with a covered reply to a conditional loss, using only View."""

from junqi._engine import defence_lines
from junqi.search.pursuit import screen
from junqi.search.rescue import Defence


def exposed(v):
    return (
        len(v.actions) > 1
        and v.quiet < 66
        and (any(x < 0 for x in v.board[40:]) or len({i for i, _ in v.actions}) <= 3)
    )


def threats(d, move, depth):
    """Sufficient conditions only. All other enemies retain their entire support."""
    v = d.v
    result = {}
    for pos, possible in sorted(d.guard.known.items()):
        if len(possible) == 1:
            continue
        bad = []
        for rank in sorted(possible):
            masks = d.masks.copy()
            masks[pos] = 1 << rank
            if defence_lines(v.board, masks, v.quiet, [move], depth, False)[0]:
                bad.append(rank)
        if bad:
            result[pos] = bad
    return result


def candidates(v, move):
    if not exposed(v):
        return
    d = Defence(v)
    g = d.guard
    if g.forced or g.danger or move in g.probes:
        return
    if d.check([move], 2, True) or d.check([move], 2, False):
        return
    safe = d.check(v.actions, 2, True)
    if not safe:
        return
    safe = screen(v, move, safe)
    if not safe:
        return
    # Prefer covering three enemy turns. A two-turn guarantee is not an
    # answer to a three-turn threat. Keep the proof horizons aligned.
    strong = d.check(sorted(safe), 3, True)
    if strong and not d.check([move], 3, True):
        danger = threats(d, move, 3)
        if danger:
            return 3, sorted(strong), danger
    danger = threats(d, move, 2)
    if danger:
        return 2, sorted(safe), danger


def proposal(v, move, prior, options):
    depth, held, danger = options
    allowed = set(held)
    idx = max(
        (i for i, m in enumerate(v.actions) if m in allowed), key=prior.__getitem__
    )
    return {
        "depth": depth,
        "moves": [move, v.actions[idx]],
        "held": held,
        "conditions": sorted(danger.items()),
    }


def restore(payload):
    import torch

    from junqi.models.shelter import WIDTH

    mode = payload["mode"]
    if mode in ("risk", "short") and set(payload) == {"mode"}:
        return mode, None
    if mode == "learned" and set(payload) == {"mode", "weights"}:
        w = payload["weights"]
        if (
            isinstance(w, torch.Tensor)
            and w.shape == (WIDTH + 1,)
            and w.dtype == torch.float32
            and torch.isfinite(w).all()
        ):
            return mode, w
    raise ValueError("invalid shelter policy")


def select(mode, x, weights):
    from junqi.models.shelter import gain

    if mode == "risk":
        return min(x[:2]).item() >= 0.25
    if mode == "short":
        return x[2:5].mean().item() > 0.05
    if mode == "learned":
        return gain(x, weights).item() > 0.05
    raise ValueError("unknown shelter mode")


def evaluate(actor, v, move, prior):
    from junqi.models.shelter import features

    options = candidates(v, move)
    if not options:
        return
    plan = proposal(v, move, prior, options)
    try:
        x = features(actor, v, plan, prior)
    except ArithmeticError:
        return dict(**plan, unavailable=True, use=False)
    mode, weights = actor.search.shelter
    return dict(**plan, inputs=x.tolist(), use=select(mode, x, weights))


def reconsider(actor, v, result, prior):
    move = v.actions[result.index(max(result))]
    plan = evaluate(actor, v, move, prior)
    if not plan or not plan["use"]:
        return result
    return [float(m == plan["moves"][1]) for m in v.actions]
