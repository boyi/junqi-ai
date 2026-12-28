"""Review exposed senior moves after 048, pricing alternatives on shared armies."""

import torch

from junqi._engine import counterattacks, raids
from junqi.models.contact import LIMIT
from junqi.models.cover import eligible, roles, tokens
from junqi.search.balanced import sample
from junqi.search.contact import exposed
from junqi.search.evidence import combat
from junqi.search.horizon import compare, permit

# About one tempo in the material regression. This gates search, not the move.
TEMPO = 0.05


def outcome(board, move):
    i, j = move
    if board[j] and combat(board[i], -board[j]) != 1:
        return 0
    return 2 if exposed(board, move) else 1


def condition(worlds, move, alive, bomb):
    """Reweight the same legal boards for both moves, never pick per hidden board."""
    groups = [[], [], []]
    for b in worlds:
        groups[outcome(b, move)].append(b)
    if not groups[2]:
        return []
    n = len(worlds)
    # Shrink towards the original sample and limit duplication of rare armies.
    mass = (1 - alive, alive * (1 - bomb), alive * bomb)
    result = []
    for bucket, prob in zip(groups, mass, strict=True):
        size = len(bucket)
        if not size:
            continue
        count = min(3 * size, round(0.25 * size + 0.75 * n * prob))
        result.extend(bucket[(2 * k + 1) * size // (2 * count)] for k in range(count))
    return result


def proposal(v, moves, worlds, cost, raw):
    """Keep the incumbent unless a safer move also improves the net exchange."""
    scores = counterattacks(v.board, worlds, moves, cost)
    value = [gain - risk for gain, _, risk in scores]
    first = moves[0]
    old = sum(exposed(b, first) for b in worlds)
    for i in sorted(range(1, len(moves)), key=value.__getitem__, reverse=True):
        if value[i] <= value[0]:
            break
        other = moves[i]
        if sum(exposed(b, other) for b in worlds) >= old:
            continue
        # Do not open a new immediate flag raid on any common sample.
        if any(
            new and not prior
            for prior, new in (raids(b, v.quiet, (first, other)) for b in raw)
        ):
            continue
        return other
    return None


@torch.no_grad()
def reconsider(actor, v, ev, guard, pred, dist):
    if len(v.history) >= LIMIT or guard.danger or guard.forced or v.quiet >= 24:
        return dist
    best = max(dist)
    first = v.actions[dist.index(best)]
    if not eligible(v, first) or dist.count(best) != 1:
        return dist
    role = roles(v, ev, first)
    if not any(r[1] for r in role):
        return dist
    search = actor.search
    rank = v.board[first[0]]
    x, revised = tokens(v, ev, pred, search.contact)
    alive, bomb = search.cover(x[None], x.new_tensor([role]), torch.tensor([rank]))[
        0
    ].tolist()
    if alive * bomb * (search.material[rank] - search.material[10]) < TEMPO:
        return dist
    order = sorted(range(len(dist)), key=dist.__getitem__, reverse=True)
    moves = [first]
    for idx in order[1:4]:
        candidate = v.actions[idx]
        if dist[idx] >= 0.03 and permit(v, guard, (first, candidate)):
            moves.append(candidate)
    if len(moves) == 1:
        return dist
    rows = revised.tolist()
    raw = list(sample(v, ev, rows, tag="cover-price", count=64))
    worlds = condition(raw, first, alive, bomb)
    if not worlds:
        return dist
    alt = proposal(v, moves, worlds, search.material, raw)
    if alt is None:
        return dist
    # Independently recheck longer continuations on both original rank estimates.
    for weights, tag in ((pred, "cover"), (rows, "cover-check")):
        gain = compare(actor, v, ev, weights, (first, alt), tag)
        if gain is None or gain <= 0:
            return dist
    result = list(dist)
    i, j = map(v.actions.index, (first, alt))
    result[i], result[j] = result[j], result[i]
    return result
