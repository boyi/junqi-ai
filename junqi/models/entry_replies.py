"""Predict the next three moves after a flag approach from player views only."""

from functools import lru_cache

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models.belief import possibilities
from junqi.models.informed import PRIOR, assess
from junqi.models.policy import encode
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import entrances

# Additional features evaluate the counterfactual where the mover survives.
ROUTES = 12
LOCAL = 23
PRIORS = 7
WIDTH = len(PRIOR) + LOCAL + PRIORS + ROUTES


def distance(i, j):
    return (abs(i // 5 - j // 5) + abs(i % 5 - j % 5)) / 15


def footprint(v, known, flag, target):
    """Enemy endpoints implied by public mobility, not by a sampled enemy rank."""
    b = list(v.board)
    for pos, ranks in known.items():
        b[pos] = -min(ranks)
    home = entrances(flag)
    goal = set().union(*(entrances(i) for i in target))
    current = {j for _, j in moves(b, 1)}
    result = []
    for i, j in v.actions:
        # Geometry only. The input contains a separate estimate of surviving.
        piece = b[i]
        after = b.copy()
        after[j], after[i] = piece, 0
        replies = moves(after, 1)
        direct = [p for p, d in replies if d == j]
        possible = [
            p
            for p in direct
            if any(r <= 10 and combat(r, piece) != 2 for r in known[p])
        ]
        # A turned rail path may require an engineer. This feature is an
        # upper bound on pressure and is never used as a proof or legality mask.
        land = {d for _, d in replies}
        next_moves = moves(after, 0)
        support = {d for p, d in next_moves if p != j}
        onward = {d for p, d in next_moves if p == j}
        result.append(
            [
                i in current,
                j in current,
                bool(direct),
                bool(possible),
                min(len(possible), 4) / 4,
                flag in land,
                len(land & home) / 3,
                len(support & home) / 3,
                len(support & goal) / len(goal),
                len(onward & goal) / len(goal),
                bool(onward.intersection(target)),
                min(len(onward), 20) / 20,
            ]
        )
    return result


def constrained(history):
    # Reconstruct the moving side's deductions, including blocked straight
    # tracks, railway detours and inventory consumed by captured pieces.
    ev = Evidence(history)
    return {cell: sorted(ev.options[token]) for cell, token in ev.at.items()}


@lru_cache(maxsize=1024)
def context(v, exact=False):
    known = constrained(v.history) if exact else possibilities(v.history)
    flag = v.board.index(12)
    target = {j for j in (1, 3) if 12 in known.get(j, ())}
    if -12 in v.board:
        target = {v.board.index(-12)}
    if not target:
        raise ValueError("no possible flag")
    recent = [move[1:3] for move in v.history[-3:][::-1]]
    recent.extend([(-1, -1)] * (3 - len(recent)))
    rows = []
    for (i, j), space in zip(v.actions, footprint(v, known, flag, target), strict=True):
        r = v.board[i]
        ranks = known.get(j, ())
        local = [
            r / 10,
            r == 1,
            r == 10,
            v.moved[i],
            v.moved[j],
            i in CAMPS,
            j in BASES,
            distance(i, flag),
            distance(j, flag),
            min(distance(i, f) for f in target),
            min(distance(j, f) for f in target),
            abs(i // 5 - j // 5) / 11,
            abs(i % 5 - j % 5) / 4,
            min(ranks, default=0) / 12,
            max(ranks, default=0) / 12,
            len(ranks) / 12,
            10 in ranks,
        ]
        for src, dst in recent:
            local.extend([j == dst, j == src])
        rows.append(local + space)
    return torch.tensor(rows, dtype=torch.float32)


@torch.no_grad()
def inputs(actor, views, *, exact=False):
    x = encode(views, informed=True)
    if exact:
        for i, v in enumerate(views):
            fields, allowed = assess(v, known=constrained(v.history))
            x.tactics[i, : len(v.actions)] = torch.tensor(fields, dtype=x.tactics.dtype)
            x.mask[i, : len(v.actions)] = torch.tensor(allowed)
    n, pad = x.mask.shape
    legal = (
        torch.arange(pad)[None] < torch.tensor([len(v.actions) for v in views])[:, None]
    )
    raw = x._replace(mask=legal)
    scores = []
    for policy in (actor.search.replies, actor):
        logits = policy(raw)
        gap = (logits - logits.amax(1, keepdim=True)).clamp_min(-16)
        scores.extend([gap / 16, logits.softmax(1), (gap == 0).float()])
    scores.append(x.mask.float())
    fields = torch.zeros(n, pad, LOCAL + ROUTES)
    for i, v in enumerate(views):
        fields[i, : len(v.actions)] = context(v, exact)
    return torch.cat([x.tactics, torch.stack(scores, -1), fields], -1), legal


class EntryReplies(nn.Module):
    """Compare each legal move with the best alternatives in its own position."""

    def __init__(self, *, local=False):
        super().__init__()
        self.local = local
        self.exact = False
        self.encoder = nn.Sequential(
            nn.Linear(WIDTH, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def features(self, actor, views):
        return inputs(actor, views, exact=self.exact)

    def forward(self, x, legal):
        if self.local:
            # Same architecture and initialization, no counterfactual routes.
            x = torch.nn.functional.pad(x[..., :-ROUTES], (0, ROUTES))
        z = self.encoder(x)
        pool = z.masked_fill(~legal.unsqueeze(-1), -torch.inf).amax(1, keepdim=True)
        logits = self.head(torch.cat([z, pool.expand_as(z)], -1)).squeeze(-1)
        return logits.masked_fill(~legal, -torch.inf)


@torch.no_grad()
def advance(actor, student, sims):
    live = [s for s in sims if not s.game.is_terminal()]
    if not live:
        return
    views = [s.decision() for s in live]
    unique = list(dict.fromkeys(views))
    choice = student(*student.features(actor, unique)).argmax(1).tolist()
    actions = {v: v.actions[i] for v, i in zip(unique, choice, strict=True)}
    for s, v in zip(live, views, strict=True):
        s.move(actions[v])


def restore(weights):
    from junqi.models.formation import restore_into

    if (
        not isinstance(weights, dict)
        or set(weights) != {"local", "state"}
        or type(weights["local"]) is not bool
    ):
        raise ValueError("invalid entry reply checkpoint")
    with torch.random.fork_rng(devices=[]):
        return restore_into(EntryReplies(local=weights["local"]), weights["state"])
