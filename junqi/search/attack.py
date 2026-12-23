"""Prove a short plan before considering a probabilistic attack."""

from junqi._engine import attack_support, forced_lines, relays
from junqi.search.balanced import sample
from junqi.search.endgame import terminal_moves


def prove(v, known):
    masks = [0] * 60
    for cell, ranks in known.items():
        masks[cell] = sum(1 << r for r in ranks)
    return forced_lines(v.board, masks, v.quiet, 4)


def options(v, guard, breaches, original):
    if guard.forced or guard.danger or v.quiet >= 67:
        return []
    moves = sorted(m for m in guard.allowed - breaches if m[1] < 15 and m != original)
    if not moves:
        return []
    wins, losses, risks = terminal_moves(v, guard)
    if wins:
        return []
    return [m for m in moves if m not in losses and m not in risks]


def proposed(v, original, e, rows, guard, breaches):
    candidates = options(v, guard, breaches, original)
    if not candidates:
        return
    worlds = list(sample(v, e, rows, tag="attack", count=16))
    scores = attack_support(v.board, v.quiet, worlds, [original, *candidates])
    best = sorted(
        (-n, m) for m, (n, common) in zip(candidates, scores[1:], strict=True)
        if common and n >= 12 and n >= scores[0][0] + 4
    )
    if not best:
        return
    count, move = best[0]
    pair = [original, move]
    fresh = list(sample(v, e, rows, tag="attack-check", count=32))
    check = attack_support(v.board, v.quiet, fresh, pair)
    old, new = [n for n, _ in check]
    combined = attack_support(v.board, v.quiet, worlds + fresh, [move])[0]
    risk = [relays(b, v.quiet, pair) for b in worlds + fresh]
    accept = (new >= 24 and new >= old + 8 and combined[1]
              and not any(b and not a for a, b in risk))
    return dict(moves=pair, counts=[scores[0][0], -count], check=[old, new],
                common=combined[1], risks=list(map(sum, zip(*risk))), accept=accept)


def intervention(v, original, e, rows, guard, breaches, *, conditional):
    """Return an auditable reason only if the committed root move changes."""
    depth, winning = prove(v, guard.known)
    if winning:
        if original in winning or original in terminal_moves(v, guard)[0]:
            return
        return dict(moves=[original, winning[0]], depth=depth)
    if conditional:
        info = proposed(v, original, e, rows, guard, breaches)
        if info and info["accept"]:
            return dict(depth=0, **info)


def rescore(v, result, e, rows, guard, breaches, *, conditional):
    original = v.actions[result.index(max(result))]
    info = intervention(v, original, e, rows, guard, breaches, conditional=conditional)
    if info:
        return [float(m == info["moves"][1]) for m in v.actions]
    return result
