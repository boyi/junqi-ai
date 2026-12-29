"""Look one response beyond a quiet approach, using the incumbent chooser on public branches."""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum

import torch

from junqi._engine import moves
from junqi.agents.baselines import threats
from junqi.agents.inference import neural_prior
from junqi.envs.game import BASES, reconstruct
from junqi.models.engagement import posterior
from junqi.models.reaction import probabilities
from junqi.search.corridor import approaches
from junqi.search.evidence import ORIGINS, combat, turns
from junqi.search.guard import after, entrances
from junqi.search.sampling import opening
from junqi.search.tree import Search

LIMIT = 3
NAMES = (
    "unmodeled",
    "available",
    "searched",
    "follow",
    "different_attack",
    "quiet_pivot",
    "recover",
    "lose_access",
    "lose_engineer",
    "danger",
    "home_raid",
    "lost_officer",
    "old_home_raid",
    "old_engineer",
    "old_hq",
    "withdraw",
    "stage_engineer",
)


@dataclass(frozen=True)
class Forecast:
    features: tuple[float, ...]
    # Each branch stores the predicted public event, its weight and 061's next action.
    branches: tuple[tuple[tuple[int, ...], float, tuple[int, int]], ...]


def public_child(v, stage, reply):
    history = [(*e[:4], *e[5:]) for e in v.history]
    events = [*history, (0, *stage, 0, -1, -1), reply]
    return reconstruct(opening(v), 0, events[0][0], events)


def outcomes(board, ranks, i, d, occupied, weights):
    """Group by public result before choosing a continuation, including ambiguous captures."""
    if not board[d]:
        return {(1, i, d, 0, -1, -1): 1.0}
    limit = 1 if turns(i, d, occupied) else 10
    possible = [r for r in sorted(ranks) if r <= limit]
    mass = [max(1e-12, weights[r - 1]) for r in possible]
    total = fsum(mass)
    if not total:
        raise ValueError("no mobile attacker consistent with this reply")
    events = defaultdict(float)
    for r, w in zip(possible, mass, strict=True):
        k = combat(r, board[d])
        if r == 9 and k in (2, 3):
            # This reveals an unknown flag position. Never invent or look up the square.
            events[None] += w / total
            continue
        flag = board.index(12) if board[d] == 9 and k in (1, 3) else -1
        events[(1, i, d, k, flag, -1)] += w / total
    return dict(events)


def reaction(net, v, move):
    b = after(list(v.board), *move)
    h = v.history + ((0, *move, 0, b[move[1]], -1, -1),)
    return b, probabilities(net, b, h, v.quiet + 1)


@torch.no_grad()
def baseline(search, actor, u):
    scores = Search.refine(search, actor, u, neural_prior(actor, u))
    return u.actions[scores.index(max(scores))]


@torch.no_grad()
def forecast(search, actor, v, prepared, old, stage, j):
    ev, g, _, _, safe = prepared
    if stage not in safe.get(j, ()) or v.board[stage[1]] or v.board[old[1]]:
        raise ValueError("expected a quiet candidate")
    net = search.reaction
    ref, alt = reaction(net, v, old)
    b, reply = reaction(net, v, stage)
    home = entrances(v.board.index(12))
    units = approaches(b, j)
    if not units:
        raise ValueError("no engineer approach")
    dist = posterior(search, v, ev, search.distribution(ev, v.history))
    weights = dict(zip(ORIGINS, dist.tolist(), strict=True))
    occupied = {i for i, r in enumerate(b) if r}
    x = defaultdict(float)
    x["old_hq"] = float(
        any(d in (1, 3) and 12 in g.known.get(d, ()) for _, d in moves(ref, 0))
    )
    x["withdraw"] = (
        max(0, (stage[1] // 5 - stage[0] // 5) / 11) if v.board[stage[0]] >= 7 else 0.0
    )
    x["stage_engineer"] = float(v.board[stage[0]] == 1)
    for (_, d), p in alt.items():
        if d in home:
            x["old_home_raid"] += p
        if ref[d] == 1 and d not in BASES:
            x["old_engineer"] += p

    weighted = []
    for (i, d), p in reply.items():
        if d in home:
            x["home_raid"] += p
        results = outcomes(b, g.known[i], i, d, occupied, weights[ev.at[i]])
        for event, w in results.items():
            q = p * w
            if event is None:
                x["unmodeled"] += q
                continue
            if event[3] == 4:
                x["danger"] += q
                x["lose_access"] += q
                continue
            u = public_child(v, stage, event)
            if threats(u):
                x["danger"] += q
            if event[3] in (1, 3):
                if d in units:
                    x["lose_engineer"] += q
                if 7 <= b[d] <= 9:
                    x["lost_officer"] += q
            if i == j or not any(
                dst == j and u.board[src] == 1 for src, dst in u.actions
            ):
                x["lose_access"] += q
                continue
            x["available"] += q
            weighted.append((q, event, u))

    # Rank by mass of each observation, never by the best private-world continuation.
    branches = []
    for p, event, u in sorted(weighted, key=lambda a: (-a[0], a[1]))[:LIMIT]:
        m = baseline(search, actor, u)
        branches.append((event, p, m))
        x["searched"] += p
        if m[1] == j and u.board[m[0]] == 1:
            x["follow"] += p
        elif u.board[m[1]]:
            x["different_attack"] += p
        else:
            x["quiet_pivot"] += p
        if event[3] == 1 and m[1] == event[2]:
            x["recover"] += p
    return Forecast(tuple(x[k] for k in NAMES), tuple(branches))
