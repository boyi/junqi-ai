"""Score the chance that the same intruder wins the next capture too."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.models.ambush import WIDTH
from junqi.search.evidence import combat
from junqi.search.guard import after
from junqi.search.paired_reply import check

# After a failed probe only a moving officer of rank 3..9 can remain.
# These all have the same mobility. Engineers cannot beat the attackers.
GEOMETRY = 4


def targets(v, m):
    check(v)
    i, j = m
    if (
        m not in v.actions
        or not 2 <= v.board[i] <= 9
        or v.board[j] != -13
        or not v.moved[j]
    ):
        raise ValueError("expected attack on a moved unknown")
    b = [r if r != -13 else -2 for r in v.board]
    b[i] = 0
    b[j] = -9
    out = []
    for a, d in moves(b, 1):
        if a != j or not 1 <= b[d] <= 8:
            continue
        follow = after(b, j, d)
        # Our best surviving recapturer, excluding bombs and equal trades.
        cover = max(
            (follow[p] for p, q in moves(follow, 0) if q == d and follow[p] <= 9),
            default=0,
        )
        out.append((b[d], cover, v.moved[d]))
    return out


def geometry(v, m):
    out = targets(v, m)
    rows = []
    for r in range(1, 11):
        # Include newly opened railways through the vacated square.
        hits = [
            (x, c, seen)
            for x, c, seen in out
            if v.board[m[0]] < r <= 9 and combat(r, x) == 1
        ]
        rows.append(
            [
                len(hits),
                max((x for x, _, _ in hits), default=0),
                sum(c <= r for _, c, _ in hits),
                sum(seen for _, _, seen in hits),
            ]
        )
    return rows


def features(row, geom):
    # The saved contact table stores each probability in float32. Round
    # before summing at inference too, even when the caller has doubles.
    row = torch.tensor(row, dtype=torch.float32).tolist()
    # Include the posterior mass under which the geometry permits a double.
    return [
        *row,
        *[x for group in geom for x in group],
        sum(p for p, g in zip(row[:10], geom, strict=True) if g[0]),
    ]


SIZE = WIDTH + GEOMETRY * 10 + 1


def possible(x):
    return x[:, WIDTH : WIDTH + 10 * GEOMETRY : GEOMETRY] > 0


class Response(nn.Module):
    """One rank posterior for the offered piece. A separate reply per attack."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(SIZE))
        self.register_buffer("scale", torch.ones(SIZE))
        self.rank = nn.Sequential(nn.Linear(27, 40), nn.SiLU(), nn.Linear(40, 10))
        self.reply = nn.Sequential(
            nn.Linear(SIZE, 48),
            nn.SiLU(),
            nn.Linear(48, 24),
            nn.SiLU(),
            nn.Linear(24, 10),
        )

    def forward(self, x):
        z = (x - self.mean) / self.scale
        # Opponent location and history are shared. Exclude our attacker
        # and the cover behind the target from the rank correction.
        common = torch.cat((z[:, :10], z[:, 21:38]), 1)
        prior = x[:, :10]
        logits = prior.clamp_min(1e-9).log() + self.rank(common)
        return logits.masked_fill(prior <= 0, -torch.inf), self.reply(z)


def joint(x, logits, reply):
    return logits.softmax(1) * reply.sigmoid() * possible(x)


@torch.no_grad()
def predict(nets, x):
    if (
        not nets
        or x.ndim != 2
        or x.shape[1] != SIZE
        or not torch.isfinite(x).all()
        or not (x[:, :10] > 0).any(1).all()
    ):
        raise ValueError("invalid response inputs")
    return torch.stack([joint(x, *net(x)) for net in nets]).mean(0).sum(1)


def load(path):
    nets = []
    with torch.random.fork_rng(devices=[]):
        for state in torch.load(path, weights_only=True, map_location="cpu"):
            net = Response()
            net.load_state_dict(state)
            nets.append(net.eval())
    if not nets:
        raise ValueError("empty response model")
    return nets
