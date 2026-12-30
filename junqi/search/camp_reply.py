"""Enumerate possible observations after an approach, including interruptions.

A reply is a public event, not an opponent rank or a private legal-move list.
Commander losses that would expose a new opposing flag share a single outcome
per move. Its as-yet-unknown square must never become a model input.
"""

from dataclasses import dataclass
from math import fsum, isclose

import torch

from junqi.envs.game import CAMPS
from junqi.models.engagement import posterior
from junqi.search.evidence import ORIGINS
from junqi.search.guard import entrances
from junqi.search.intent import outcomes, public_child, reaction

BRANCH = (
    "from_target",
    "enters_old",
    "enters_camp",
    "takes_officer",
    "takes_engineer",
    "captures",
    "trade",
    "home_entry",
    "probe_available",
    "old_available",
    "has_reply_search",
    "search_probe",
    "search_old",
    "search_capture",
    "new_flag",
    "attacks_stage",
    "moved",
)
PLAN = (
    "old_camp",
    "same_origin",
    "contestable",
    "camp_thief",
    "target_can_leave",
    "back_to_old",
    "on_camp",
    "camp_return",
)


@dataclass(frozen=True)
class Observation:
    event: tuple[int, ...]
    mass: float
    features: tuple[float, ...]


@dataclass(frozen=True)
class Tree:
    plan: tuple[float, ...]
    replies: tuple[Observation, ...]


def event_key(e):
    p, i, d, _, _, away = e
    return (p, i, d, -1, -1, -1) if away >= 0 else tuple(e)


def continuation(v, b, old, stage, j, event, lookup):
    _, i, d, k, _, _ = event
    child = None if k in (-1, 4) else public_child(v, stage, event)
    can_probe = bool(
        child
        and i != j
        and any(y == j and child.board[x] == 1 for x, y in child.actions)
    )
    move = lookup.get(event)
    if move and (not child or move not in child.actions):
        raise ValueError("forecast is inconsistent with the public event")
    takes = k in (1, 3)
    return tuple(
        map(
            float,
            (
                i == j,
                d == old[1],
                d in CAMPS,
                takes and d == old[0],
                takes and b[d] == 1,
                k == 1,
                k == 3,
                d in entrances(b.index(12)),
                can_probe,
                bool(child and old in child.actions),
                move is not None,
                bool(move and move[1] == j and child.board[move[0]] == 1),
                move == old,
                bool(move and child.board[move[1]]),
                k == -1,
                d == stage[1],
                v.moved[i],
            ),
        )
    )


@torch.no_grad()
def project(search, v, old, stage, target, forecast, prepared):
    if (
        old == stage
        or old not in v.actions
        or stage not in v.actions
        or v.board[stage[1]]
        or v.board[old[1]]
        or v.board[target] != -13
        or any(r < 0 and r not in (-12, -13) for r in v.board)
    ):
        raise ValueError("expected quiet alternatives and a masked observation")
    ev, g = prepared[:2]
    b, probabilities = reaction(search.reaction, v, stage)
    dist = posterior(search, v, ev, search.distribution(ev, v.history))
    weights = dict(zip(ORIGINS, dist.tolist(), strict=True))
    occupied = {i for i, r in enumerate(b) if r}
    lookup = {tuple(e): tuple(m) for e, _, m in forecast.branches}
    camp = old[1] in CAMPS
    replies = []
    for (i, d), q in probabilities.items():
        for e, w in outcomes(b, g.known[i], i, d, occupied, weights[ev.at[i]]).items():
            event = e if e is not None else (1, i, d, -1, -1, -1)
            x = continuation(v, b, old, stage, target, event, lookup)
            replies.append(Observation(event, q * w, x))
    if (
        not isclose(fsum(r.mass for r in replies), 1.0, abs_tol=1e-8)
        or len({r.event for r in replies}) != len(replies)
        or not lookup.keys() <= {r.event for r in replies}
    ):
        raise ValueError("reply projection lost mass or merged events")
    contest = any(d == old[1] for i, d in probabilities)
    back = fsum(q for e, q, m in forecast.branches if tuple(m) == old)
    plan = tuple(
        map(
            float,
            (
                camp,
                old[0] == stage[0],
                contest,
                (target, old[1]) in probabilities,
                any(i == target for i, d in probabilities),
                back,
                fsum(q for (i, d), q in probabilities.items() if d == old[1]),
                camp * back,
            ),
        )
    )
    return Tree(plan, tuple(replies))
