"""Estimate the terminal score difference of bombing vs keeping the bomb.

Produce a row for *every* feasible rank before a referee supplies a training
label. The deployed policy only sees their normalized posterior average.
"""

from math import fsum
from typing import NamedTuple

import torch

from junqi.envs.game import CAMPS
from junqi.models import reply_graph
from junqi.models.survivor import evidence
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.exchange import trade
from junqi.search.paired import advance
from junqi.search.paired_reply import check
from junqi.search.sampling import supported
from junqi.search.sequence import hypotheses
from junqi.search.tree import Simulation, estimates

COLUMNS = (
    "old_bomb",
    "senior",
    "spent",
    "advance",
    "reserve",
    "attack",
    "hide",
    "repeat",
    "lost",
    "major",
    "commander",
    "engineer",
    "contact_gain",
    "reply_loss",
    "pursuit",
    "loss_delta",
    "senior_delta",
    "flag_delta",
    "early",
    "late",
)


class Panel(NamedTuple):
    ranks: tuple[int, ...]
    probabilities: tuple[float, ...]
    rows: tuple[tuple[float, ...], ...]


def posterior(actor, v, ev, cell, ranks):
    pred = evidence(actor, v, ev)[ORIGINS.index(ev.at[cell])].tolist()
    p = [max(1e-7, pred[r - 1]) for r in ranks]
    return tuple(x / fsum(p) for x in p)


def casualties(history):
    own = [
        r
        for side, _, _, k, r, *_ in history
        if (side and k in (1, 3, 4)) or (not side and k in (2, 3))
    ]
    return len(own), sum(7 <= r <= 9 for r in own), int(12 in own)


def signals(bomb, keep, target):
    """Use the public events from each hypothetical line, from our side."""
    a, b = [s.history[-len(s.prefix) :] for s in (bomb, keep)]
    reply = b[1] if len(b) > 1 else None
    return (
        int(bool(reply and reply[3] == 1)),
        int(bool(reply and reply[1] == target and reply[3] == 1)),
        *(y - x for x, y in zip(casualties(a), casualties(b), strict=True)),
    )


@torch.no_grad()
def panel(actor, v, pair, old, response=None):
    check(v)
    i, j = pair.bomb
    a, b = pair.keep
    if (
        old not in pair
        or any(m not in v.actions for m in pair)
        or v.board[i] != 10
        or v.board[j] != -13
        or not v.moved[j]
        or (v.board[a] == 10 and v.board[b])
        or (v.board[b] and b != j)
    ):
        raise ValueError("expected an active target and two legal alternatives")
    ev = Evidence(v.history, stable_sampling=True)
    ranks = tuple(sorted(supported(ev)[j]))
    if not ranks or min(ranks) < 1 or max(ranks) > 10:
        raise ValueError("expected mobile target")
    p = posterior(actor, v, ev, j, ranks)
    boards = hypotheses(actor, v, j, ranks)
    if not boards:
        return
    if len(boards) != len(ranks) * 3:
        raise ValueError("incomplete panel")
    sims = []
    for board in boards:
        for m in pair:
            s = Simulation(board, v.history)
            s.move(m)
            sims.append(s)
    diff = []
    for ply in range(2, 9):
        if response is None:
            advance(actor.search.replies if ply <= 3 else actor, sims)
        else:
            reply_graph.advance(response, actor.search.replies, sims)
        if ply in (4, 8):
            values = list(estimates(actor.search, sims))
            diff.append([x - y for x, y in zip(values[::2], values[1::2], strict=True)])
    report = [
        (*signals(x, y, j), d, h)
        for x, y, d, h in zip(sims[::2], sims[1::2], *diff, strict=True)
    ]
    cost = actor.search.material
    rows = []
    for k, r in enumerate(ranks):
        raw = [
            old == pair.bomb,
            9 in v.board,
            v.board.count(10) == 1,
            j >= 40,
            v.board[a] / 9,
            b == j,
            b in CAMPS,
            ev.kills[ev.at[j]] > 0,
            b == j and combat(v.board[a], r) == 2,
            7 <= r <= 9,
            r == 9,
            r == 1,
            trade(10, r, cost) - (trade(v.board[a], r, cost) if b == j else 0),
        ]
        raw.extend(fsum(xs) / 3 for xs in zip(*report[k * 3 : k * 3 + 3], strict=True))
        if len(raw) != len(COLUMNS):
            raise ValueError("unexpected width")
        rows.append(tuple(map(float, raw)))
    return Panel(ranks, p, tuple(rows))


def expectation(x):
    if (
        not x.ranks
        or len(set(x.ranks)) != len(x.ranks)
        or any(r not in range(1, 11) for r in x.ranks)
    ):
        raise ValueError("invalid support")
    weights = torch.as_tensor(x.probabilities, dtype=torch.float64)
    rows = torch.as_tensor(x.rows, dtype=torch.float64)
    if (
        weights.shape != (len(x.ranks),)
        or rows.shape != (len(x.ranks), len(COLUMNS))
        or not torch.isfinite(rows).all()
        or not torch.isfinite(weights).all()
        or not (weights > 0).all()
        or abs(float(weights.sum()) - 1) > 1e-6
    ):
        raise ValueError("invalid panel")
    return weights @ rows


class Estimate(NamedTuple):
    gap: float
    spread: float
    early: float
    late: float


def predict(weights, x):
    """No labels: integrate every legal hypothesis before ranking the two moves."""
    row = expectation(x)
    if (
        weights.ndim != 2
        or weights.shape[1] != len(COLUMNS) + 1
        or not len(weights)
        or not torch.isfinite(weights).all()
    ):
        raise ValueError("invalid value ensemble")
    values = weights[:, 0] + weights[:, 1:] @ row
    return Estimate(
        float(values.mean()),
        float(values.std(unbiased=False)),
        float(row[-2]),
        float(row[-1]),
    )
