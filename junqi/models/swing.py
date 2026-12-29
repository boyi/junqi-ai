"""Expected change in terminal score for a contact against one quiet move."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models.conversion import WIDTH as CONTACT
from junqi.models.conversion import features
from junqi.models.engagement import posterior
from junqi.search.containment import mobility_bounds
from junqi.search.endgame import mobile
from junqi.search.evidence import ORIGINS, Evidence, combat
from junqi.search.guard import Guard, after

WIDTH = CONTACT + 30


def reference(v, ev, g, quiet):
    if quiet not in v.actions or v.board[quiet[1]]:
        raise ValueError("expected a legal quiet alternative")
    i, j = quiet
    b = after(g.possible, i, j)
    lo, hi = mobility_bounds(ev)
    count = mobile(v.board, 0)
    home = b.index(12)
    us = moves(b, 0)
    replies = moves(b, 1)
    targets = {y for _, y in replies if b[y] > 0}
    exposed = {y for y in targets if y not in BASES and b[y] <= 10}
    return [
        v.quiet,
        v.quiet >= 48,
        v.quiet >= 68,
        v.quiet == 69,
        count,
        lo,
        hi,
        count - hi,
        count - lo,
        len(us),
        len({x for x, _ in us}),
        sum(b[y] < 0 for _, y in us),
        len(replies),
        len({x for x, _ in replies}),
        sum(b[y] > 0 for _, y in replies),
        len(targets),
        len(exposed),
        sum(b[y] == 11 for y in targets),
        home in targets,
        j in targets,
        max((b[y] for y in exposed), default=0),
        v.board[i],
        v.board[i] == 1,
        v.board[i] == 10,
        i in CAMPS,
        j in CAMPS,
        j < 10,
        j >= 50,
    ]


@torch.no_grad()
def design(search, v, quiet, contacts):
    """Expand all supported outcomes *before* observing any combat.

    The two distributions use the rank posterior and equal weights on
    supported ranks. They are normalized separately for each target.
    """
    if not contacts or len(set(contacts)) != len(contacts):
        raise ValueError("missing or repeated contact")
    ev = Evidence(v.history, stable_sampling=True)
    g = Guard(v, ev)
    context = reference(v, ev, g, quiet)
    rows = posterior(search, v, ev, search.distribution(ev, v.history)).tolist()
    x = torch.zeros(len(contacts), 3, WIDTH)
    mass = torch.zeros(len(contacts), 2, 3)
    for k, m in enumerate(contacts):
        i, j = m
        if m not in v.actions or j not in g.known or 12 in g.known[j]:
            raise ValueError("expected a legal non-flag contact")
        row = rows[ORIGINS.index(ev.at[j])]
        results = set()
        for rank in sorted(g.known[j]):
            t = combat(v.board[i], rank) - 1
            mass[k, 0, t] += row[rank - 1]
            mass[k, 1, t] += 1
            results.add(t)
        for t in sorted(results):
            local = features(v, m, t + 1, ev, g.known)
            x[k, t] = torch.tensor(local + context + [i == quiet[0], i in CAMPS])
    z = mass.sum(-1, keepdim=True)
    if not (z > 0).all():
        raise ValueError("missing posterior mass")
    return x, mass / z


class Swing(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 32),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(((x - self.mean) / self.scale).clamp(-5, 5)).squeeze(-1)

    def estimate(self, x, mass):
        return (mass * self(x).unsqueeze(-2)).sum(-1)


def restore(state):
    net = Swing()
    if not isinstance(state, dict) or state.keys() != net.state_dict().keys():
        raise ValueError("invalid swing parameters")
    for key, spec in net.state_dict().items():
        x = state[key]
        if (
            not isinstance(x, torch.Tensor)
            or x.shape != spec.shape
            or x.dtype != spec.dtype
            or not torch.isfinite(x).all()
            or x.abs().max() > 1000
        ):
            raise ValueError("invalid swing parameters")
    if state["scale"].min() < 0.01:
        raise ValueError("invalid swing scale")
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)
