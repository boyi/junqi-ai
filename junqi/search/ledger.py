"""Matched continuations. Unknown ranks enter only via public-history sampling."""

from math import fsum

import torch

from junqi.models import ledger
from junqi.models.policy import encode
from junqi.search import margin, matched, paired_reserve
from junqi.search.paired_reply import check

DEPTHS = (1, 3, 5, 9, 13)
COUNT = 16
SEED = 16201
PRIMARY = "combined"


def leaves(models, games, seat):
    """Exact terminal reward, otherwise both sides' resources in this hypothetical game."""
    live = [ledger.position(g, seat) for g in games if not g.is_terminal()]
    scores = iter(ledger.estimate(models, live).tolist() if live else ())
    out = []
    for g in games:
        if g.is_terminal():
            y = (1 + g.get_rewards()[seat]) / 2
            out.append((y, y))
        else:
            out.append(tuple(next(scores)))
    return tuple(out)


def student(base, path):
    from junqi.models.continuation import restore

    if path is None:
        return base.actor
    weights = torch.load(path, map_location="cpu", weights_only=True)
    return restore(base.actor.search.replies.fast.state_dict(), weights)


def choices(actor, views):
    for view in views:
        check(view)
    if not views:
        return []
    x = encode(views, informed=True).on(next(actor.parameters()).device)
    indices = actor(x).argmax(1).tolist()
    return [v.actions[i] for v, i in zip(views, indices, strict=True)]


@torch.no_grad()
def simulate(base, models, v, q, *, seed=SEED, policy=None):
    check(v)
    if (
        not v.history
        or q.old not in v.actions
        or q.new not in v.actions
        or v.board[q.new[1]]
    ):
        raise ValueError("expected a legal move and a quiet alternative")
    worlds = paired_reserve.sample(
        base.actor, base.base.nets, v, count=COUNT, seed=seed
    )
    if len(worlds) != COUNT:
        raise ValueError("incomplete draws")
    sims = list(matched.starts(v, q.old, q.new, worlds))
    return (
        worlds,
        sims,
        continue_lines(base.actor if policy is None else policy, models, sims),
    )


@torch.no_grad()
def continue_lines(actor, models, sims):
    snapshots = []
    for depth in range(1, DEPTHS[-1] + 1):
        if depth in DEPTHS:
            snapshots.append(leaves(models, [s.game for s in sims], 0))
        if depth == DEPTHS[-1]:
            break
        live = [s for s in sims if not s.game.is_terminal()]
        actions = choices(actor, [s.decision() for s in live])
        for s, m in zip(live, actions, strict=True):
            s.move(m)
    return tuple(snapshots)


def reduce_pairs(snapshots):
    if len(snapshots) != len(DEPTHS) or any(
        len(batch) != COUNT * 2 for batch in snapshots
    ):
        raise ValueError("incomplete paired continuations")
    delta = []
    for batch in snapshots:
        pairs = list(zip(batch[::2], batch[1::2], strict=True))
        delta.append(tuple(fsum(z[k] - a[k] for a, z in pairs) / COUNT for k in (0, 1)))
    return tuple(delta)


def votes(delta):
    stock = fsum(row[0] for row in delta[-3:]) / 3
    combined = fsum(row[1] for row in delta[-3:]) / 3
    return {
        "stock": stock > 0,
        **{f"d{d}": r[1] > 0 for d, r in zip(DEPTHS, delta, strict=True)},
        "combined": combined > 0,
        "veto": combined >= -0.02,
    }


class Player(margin.Player):
    def __init__(self, base, net, policy=None):
        super().__init__(base, net)
        self.policy = policy

    def select(self, v, q):
        _, _, snapshots = simulate(self.base, self.net, v, q, policy=self.policy)
        return votes(reduce_pairs(snapshots))[PRIMARY]
