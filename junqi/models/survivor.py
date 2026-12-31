"""Rank evidence at the first chance to answer a lost exchange."""

from math import log

import torch
from torch import nn

from junqi.envs.game import CAMPS
from junqi.models.engagement import posterior
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


def victim(history):
    """Return current cell, sacrificed rank and whether we attacked first."""
    if not history:
        return
    side, src, dst, result, own, *_ = history[-1]
    if not side:
        raise ValueError("expected a decision after an enemy move")
    if result == 1:
        return dst, own, False
    if len(history) >= 2:
        p, _, target, outcome, rank, *_ = history[-2]
        if not p and outcome == 2:
            if src != target:
                return target, rank, True
            if result == 0:
                return dst, rank, True


def candidate(v, old):
    z = victim(v.history)
    i, j = old
    return bool(
        z and z[0] == j and v.moved[j] and v.board[j] == -13 and 2 <= v.board[i] <= 8
    )


def evidence(actor, v, e):
    return posterior(actor.search, v, e, actor.search.distribution(e, v.history))


@torch.no_grad()
def encode(actor, v, old):
    check(v)
    if old not in v.actions or not candidate(v, old):
        raise ValueError("expected a reply against a surviving attacker")
    i, j = old
    e = Evidence(v.history, stable_sampling=True)
    t = e.at[j]
    ranks = supported(e)[j]
    if len(ranks) == 1 or max(ranks) <= v.board[i]:
        return
    if min(ranks) < 2 or max(ranks) > 9:
        raise ValueError("unexpected survivor")
    raw = evidence(actor, v, e)[ORIGINS.index(t)].tolist()
    probs = [raw[r - 1] if r in ranks else 0.0 for r in range(2, 10)]
    z = sum(probs)
    probs = (
        [x / z for x in probs]
        if z
        else [float(r in ranks) / len(ranks) for r in range(2, 10)]
    )
    _, lost, ours = victim(v.history)
    _, a, b, outcome, *_ = v.history[-1]
    attackers = [v.board[x] for x, y in v.actions if y == j]
    return [
        *[float(r in ranks) for r in range(2, 10)],
        *probs,
        *[log(max(p, 1e-6)) / 10 for p in probs],
        *[float(r in attackers) for r in range(1, 11)],
        v.board[i] / 9,
        lost / 9,
        float(ours),
        float(i in CAMPS),
        i // 5 / 11,
        abs(i % 5 - 2) / 2,
        j // 5 / 11,
        abs(j % 5 - 2) / 2,
        t // 5 / 5,
        abs(t % 5 - 2) / 2,
        float(b == j),
        float(outcome == 1),
        float(a in CAMPS),
        a // 5 / 11,
        abs(a % 5 - 2) / 2,
        min(12, e.steps[t]) / 12,
        min(5, e.kills[t]) / 5,
        min(100, len(v.history)) / 100,
        sum(r < 0 for r in v.board) / 25,
        sum(r > 0 for r in v.board) / 25,
        float(9 in v.board),
        float(-12 in v.board),
    ]


class Survivor(nn.Module):
    """Correct log odds within the ranks compatible with the full transcript."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(56, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 8)
        )

    def forward(self, x):
        logits = self.mlp(x) + x[:, 8:16].clamp_min(1e-6).log()
        return logits.masked_fill(x[:, :8] == 0, -torch.inf)


def restore(states):
    if not states:
        raise ValueError("empty ensemble")
    nets = []
    for state in states:
        net = Survivor()
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets


@torch.no_grad()
def forecast(nets, x):
    return torch.stack([m(x).softmax(1) for m in nets]).mean(0)
