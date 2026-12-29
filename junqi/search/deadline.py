"""Make the last chance to break a quiet draw an explicit decision."""

from collections import defaultdict

import torch

from junqi._engine import moves
from junqi.envs.game import BASES
from junqi.models.conversion import features
from junqi.models.engagement import posterior
from junqi.search.attack import prove
from junqi.search.blockade import analyze
from junqi.search.containment import mobility_bounds
from junqi.search.endgame import mobile, terminal_moves
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.guard import Guard, after
from junqi.search.rescue import Defence
from junqi.search.safety import choices


@torch.no_grad()
def forecast(search, critic, v, ev, known, contacts):
    """Integrate over identities twice. Uniform here means per supported rank."""
    prior = search.distribution(ev, v.history)
    rows = posterior(search, v, ev, prior).tolist()
    batch = []
    outcomes = {}
    for i, j in contacts:
        row = rows[ORIGINS.index(ev.at[j])]
        weights = defaultdict(lambda: [0.0, 0.0])
        for r in sorted(known[j]):
            key = combat(v.board[i], r)
            weights[key][0] += row[r - 1]
            weights[key][1] += 1.0
        if sum(w[0] for w in weights.values()) <= 0:
            raise ValueError("empty combat posterior")
        outcomes[i, j] = weights
        for k in weights:
            if k != 4:
                batch.append(features(v, (i, j), k, ev, known))
    predictions = iter(
        critic(torch.tensor(batch)).softmax(-1).tolist() if batch else []
    )
    estimates = {}
    for m, weights in outcomes.items():
        weighted = [[0.0, 0.0, 0.0] for _ in range(2)]
        for k, w in weights.items():
            pred = [0.0, 0.0, 1.0] if k == 4 else next(predictions)
            for index, n in enumerate(w):
                for j, prob in enumerate(pred):
                    weighted[index][j] += prob * n
        estimates[m] = [tuple(x / sum(y) for x in y) for y in weighted]
    return estimates


def exposed(guard, m):
    """Count mobile field pieces an opponent might contact after our quiet move."""
    board = after(guard.possible, *m)
    return len(
        {j for _, j in moves(board, 1) if j not in BASES and 1 <= board[j] <= 10}
    )


def close(v, guard, old, options, prior):
    quiet = [m for m in options if not v.board[m[1]] and m[1] not in BASES]
    if not quiet or (v.quiet == 69 and not v.board[old[1]]):
        return old
    risk = {m: exposed(guard, m) for m in quiet}
    safest = min(risk.values())
    if not v.board[old[1]] and safest >= exposed(guard, old):
        return old
    return max((m for m in quiet if risk[m] == safest), key=prior.__getitem__)


def select(search, v, old, prior):
    """Power down when behind, seek a profitable contact when ahead."""
    if v.quiet not in (68, 69) or len(v.actions) < 2:
        return old
    ev = Evidence(v.history, stable_sampling=True)
    low, high = mobility_bounds(ev)
    count = mobile(v.board, 0)
    ahead = count > high
    if not ahead and count > low - 2:
        return old
    if ahead and (v.board[old[1]] or not any(v.board[j] for _, j in v.actions)):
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
    possible = choices(v, guard=g) - g.losses - g.waste - g.hangs
    pool = sorted(m for m in possible if bool(v.board[m[1]]) == ahead)
    if not pool:
        return old
    safe = Defence(v, g).check(pool, 2, True)
    options = [m for m in pool if m in safe and not analyze(v, m).can_lose]
    if not options:
        return old
    weights = dict(zip(v.actions, prior, strict=True))
    if not ahead:
        return close(v, g, old, options, weights)
    if search.conversion_prior:
        return max(options, key=weights.__getitem__)
    forecasts = forecast(search, search.conversion, v, ev, g.known, options)
    score = {
        m: min(win + draw / 2 for _, draw, win in rows) for m, rows in forecasts.items()
    }
    best = max(options, key=lambda m: (score[m], weights[m]))
    return best if score[best] >= 0.60 else old


def reconsider(search, v, result, prior):
    old = v.actions[result.index(max(result))]
    chosen = select(search, v, old, prior)
    if chosen == old:
        return result
    return [float(m == chosen) for m in v.actions]
