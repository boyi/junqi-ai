"""Forecast a bomb before a proposed contact, from the acting side's View."""

from math import log

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import CAMPS, Memory
from junqi.models.engagement import posterior
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import opening, supported

STEPS = 6


def distance(i, j):
    return abs(i // 5 - j // 5) + abs(i % 5 - j % 5)


def offers(board, cell):
    attackers = [board[i] for i, j in moves(board, 0) if j == cell]
    return [
        min(len(attackers), 4) / 4,
        max(attackers, default=0) / 10,
        min(attackers, default=0) / 10,
        float(1 in attackers),
        float(10 in attackers),
        float(any(7 <= r <= 9 for r in attackers)),
    ]


def track(v, start, end, flag):
    """The latest quiet moves of the same enemy piece, in chronological order."""
    steps = []
    cell = end
    for t in range(len(v.history) - 1, -1, -1):
        away, i, j, outcome, *_ = v.history[t]
        if away and j == cell and outcome in (0, 1):
            if outcome:
                raise ValueError("a bomb cannot survive combat")
            steps.append(t)
            cell = i
    if not steps or cell != start:
        raise ValueError("inconsistent movement history")
    last = set(steps[:STEPS])
    mem = Memory(opening(v), 0, v.history[0][0])
    tokens = []
    for t, e in enumerate(v.history):
        _, i, j, _, _, red, black = e
        event = (*e[:4], red, black)
        if t not in last:
            mem.push(event)
            continue
        b = list(mem.board)
        b[i] = -10
        options = [y for x, y in moves(b, 1) if x == i]
        contacts = [b[y] for y in options if b[y] > 0]
        before = offers(b, i)
        mem.push(event)
        tokens.append(
            [
                1.0,
                min(32, len(v.history) - t) / 32,
                i // 5 / 11,
                j // 5 / 11,
                abs(i % 5 - 2) / 2,
                abs(j % 5 - 2) / 2,
                float(i in CAMPS),
                float(j in CAMPS),
                distance(i, j) / 12,
                (distance(i, flag) - distance(j, flag)) / 12,
                distance(j, flag) / 12,
                float(any(k in CAMPS for k in options)),
                min(len(options), 16) / 16,
                min(len(contacts), 4) / 4,
                max(contacts, default=0) / 12,
                float(9 not in b),
                float(bool(t and distance(v.history[t - 1][2], j) == 1)),
                *before,
                *offers(mem.board, j),
            ]
        )
    if mem.decision() != v:
        raise ValueError("observation disagrees with reconstructed prefix")
    return [[0.0] * len(tokens[0]) for _ in range(STEPS - len(tokens))] + tokens


def eligible(v, m):
    i, j = m
    return 5 <= v.board[i] <= 9 and v.board[j] == -13 and v.moved[j]


@torch.no_grad()
def features(actor, v, m):
    """No referee board, record key, future result or hidden rank is an input."""
    check(v)
    if m not in v.actions or not eligible(v, m):
        raise ValueError("expected an officer attacking a moved unknown")
    i, j = m
    e = Evidence(v.history, stable_sampling=True)
    token = e.at[j]
    if 10 not in e.options[token]:
        return
    ranks = supported(e)[j]
    if 10 not in ranks or len(ranks) == 1:
        return
    raw = actor.search.distribution(e, v.history)
    belief = posterior(actor.search, v, e, raw)[ORIGINS.index(token)].tolist()
    p = belief[9]
    h = v.board.index(12)
    static = [
        log(max(p, 1e-12)) / 10,
        p,
        *belief[:9],
        *[float(r in ranks) for r in range(1, 10)],
        v.board[i] / 9,
        i // 5 / 11,
        j // 5 / 11,
        abs(j % 5 - 2) / 2,
        token // 5 / 5,
        abs(token % 5 - 2) / 2,
        float(v.history[-1][2] == j),
        float(i in CAMPS),
        float(9 not in v.board),
        distance(j, h) / 12,
        distance(i, h) / 12,
        distance(i, j) / 12,
        min(e.steps[token], 12) / 12,
        v.quiet / 70,
        sum(x == 10 for x in v.board) / 2,
        sum(x < 0 for x in v.board) / 25,
        sum(x > 0 for x in v.board) / 25,
        sum(10 in opts for opts in e.options.values()) / 25,
        *offers(list(v.board), j),
    ]
    return static, track(v, token, j, h)


class ContactRisk(nn.Module):
    def __init__(self, width, step_width, *, temporal=True):
        super().__init__()
        self.memory = nn.GRU(step_width, 16, batch_first=True) if temporal else None
        self.head = nn.Sequential(
            nn.Linear(width + (16 if temporal else 0), 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))

    def forward(self, x, path):
        x = (x - self.mean) / self.scale
        if self.memory is not None:
            _, hidden = self.memory(path)
            x = torch.cat((x, hidden[0]), dim=1)
        return self.head(x).squeeze(-1)


def restore(payload, mode):
    nets = []
    for weights in payload[mode]:
        net = ContactRisk(44, 29, temporal=mode == "track")
        net.load_state_dict(weights)
        nets.append(net.eval())
    if not nets:
        raise ValueError("empty ensemble")
    return nets


@torch.no_grad()
def forecast(nets, static, path):
    x = torch.tensor([static], dtype=torch.float32)
    t = torch.tensor([path], dtype=torch.float32)
    return float(torch.stack([net(x, t).sigmoid() for net in nets]).mean())
