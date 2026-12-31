"""124. Choose how many own turns to defer speculative bomb exchanges."""

from math import log

import torch

from junqi.agents.baselines import threats
from junqi.envs.game import CAMPS
from junqi.models.assault import distance
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check

HORIZONS = (0, 1, 4)
OPENING = 40


def speculative(v, move):
    """Broad training pool. Stationary defenders can already have won combat."""
    i, j = move
    if v.board[i] != 10 or v.board[j] != -13 or j in (1, 3):
        return False
    if v.moved[j]:
        evidence = Evidence(v.history)
        if evidence.kills[evidence.at[j]]:
            return False
    return True


def pair(v, prior):
    """Remove only the speculative contacts. Permit a bomb to counter a capture."""
    check(v)
    if len(prior) != len(v.actions):
        raise ValueError("incompatible prior")
    a = prior.index(max(prior))
    if (
        not speculative(v, v.actions[a])
        or threats(v)
        or any(j in (1, 3) and v.board[j] < 0 for _, j in v.actions)
    ):
        return None
    for k in sorted(range(len(prior)), key=lambda x: -prior[x]):
        if prior[k] <= 0:
            break
        if k != a and not speculative(v, v.actions[k]):
            return a, k
    return None


def inputs(v, prior, indices):
    check(v)
    a, b = indices
    i, j = v.actions[a]
    u, w = v.actions[b]
    board = v.board
    e = Evidence(v.history)
    token = e.at[j]
    possible = e.options[token]
    support = [board[x] for x, y in v.actions if y == j and x != i]
    own = board.index(12)
    return [
        v.moved[j],
        min(e.steps[token], 4) / 4,
        token // 5 / 5,
        token % 5 in (0, 4),
        9 in possible,
        10 in possible,
        11 in possible,
        possible == {1},
        i // 5 / 11,
        j // 5 / 11,
        j % 5 in (0, 4),
        j // 5 in (1, 5, 6, 10),
        j < 10,
        j >= 30,
        i in CAMPS,
        distance(i, j) / 14,
        distance(own, j) / 14,
        min(3, len(support)) / 3,
        max(support, default=0) / 10,
        1 in support,
        board.count(10) / 2,
        board.count(1) / 3,
        sum(7 <= r <= 9 for r in board) / 4,
        sum(r < 0 for r in board[30:]) / 8,
        sum(r > 0 for r in board[:30]) / 8,
        sum(r > 0 for r in board) / 25,
        sum(r < 0 for r in board) / 25,
        -12 in board,
        any(h[5] >= 0 for h in v.history),
        len(v.history) / OPENING,
        v.quiet / 70,
        i == u,
        j == w,
        board[u] / 10,
        board[u] == 1,
        board[u] == 10,
        board[w] < 0,
        v.moved[w],
        w in CAMPS,
        w < 10,
        w >= 30,
        distance(w, j) / 14,
        prior[a],
        prior[b],
        min(12, log(prior[a] / prior[b])) / 12,
    ]


WIDTH = 45


class Duration(torch.nn.Module):
    """Two expected changes in terminal points, relative to allowing the exchange."""

    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Linear(WIDTH, 24),
            torch.nn.SiLU(),
            torch.nn.Linear(24, 12),
            torch.nn.SiLU(),
            torch.nn.Linear(12, 2),
            torch.nn.Tanh(),
        )

    def forward(self, x):
        return self.body(x)

    def options(self, x):
        values = self(x)
        return torch.cat((torch.zeros_like(values[..., :1]), values), dim=-1).argmax(-1)


def restore(state):
    with torch.random.fork_rng(devices=[]):
        net = Duration()
        net.load_state_dict({k: torch.tensor(a) for k, a in state.items()})
        if not all(p.isfinite().all() for p in net.parameters()):
            raise ValueError("nonfinite weights")
        return net.eval()


@torch.no_grad()
def duration(net, v, prior, indices, mode):
    if mode in ("learned", "unseen"):
        x = torch.tensor(inputs(v, prior, indices), dtype=torch.float32)
        return HORIZONS[net.options(x).item()]
    if mode == "still":
        return 0 if v.moved[v.actions[indices[0]][1]] else HORIZONS[-1]
    if mode in HORIZONS:
        return mode
    raise ValueError("unknown duration policy")


def defer(v, prior, net, mode, until):
    """None before the first offer, then an exclusive public ply deadline."""
    t = len(v.history)
    if t >= (OPENING if until is None else until):
        return None, until
    choices = pair(v, prior)
    if choices is None:
        return None, until
    if mode == "unseen":
        # Defending successfully does not set the movement bit. A target's
        # public combat record survives both quiet moves and changes of square.
        j = v.actions[choices[0]][1]
        ev = Evidence(v.history)
        token = ev.at[j]
        if ev.steps[token] or ev.kills[token]:
            return None, t if until is None else until
    if until is None:
        until = t + 2 * duration(net, v, prior, choices, mode)
    return (choices[1] if t < until else None), until
