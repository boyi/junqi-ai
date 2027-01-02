"""Will a surviving officer be taken or traded immediately? Observer inputs only."""

import json
from functools import lru_cache
from math import prod
from pathlib import Path

import torch

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models import battle202 as battle
from junqi.search.evidence import combat
from junqi.search.paired_reply import check

ROOT = Path(__file__).resolve().parents[2]
EXTRA = (
    "officer",
    "moved",
    "prior_kills",
    "support",
    "cover_rank",
    "bomb_cover",
    "wins",
    "trades",
    "bombs",
    "covered_wins",
    "exposed_wins",
    "camp_replies",
    "moved_replies",
    "multiple",
    "best_other",
    "other_contacts",
    "threaten_flag",
    "threaten_other_hq",
)
WIDTH = battle.WIDTH + len(EXTRA)


@lru_cache(maxsize=1)
def forecast():
    path = ROOT / "configs/battle202.json"
    return battle.load(json.loads(path.read_text()))


def eligible(v, m):
    i, j = m
    return (
        len(v.history) >= 30
        and 2 <= v.board[i] <= 9
        and v.board[j] == -13
        and j not in BASES
    )


def kills(history, cell):
    count = 0
    for away, i, j, z, *_ in reversed(history):
        if j == cell:
            if away:
                if z != 2:
                    raise ValueError("inconsistent survivor")
                count += 1
            else:
                count += int(z == 1)
                cell = i
    return count


def context(v, m, rows):
    i, j = m
    rank = v.board[i]
    # Hypothetical occupancy after the proposed action wins. Any enemy
    # officer capable of removing rank >= 2 has regular movement geometry.
    after = list(v.board)
    after[i], after[j] = 0, rank
    enemy = [-2 if p < 0 else p for p in after]
    replies = moves(enemy, 1)
    sources = sorted(x for x, y in replies if y == j)
    # Enemy on j after taking us. To recapture there, any friendly piece
    # already attacking j in the pre-move view might have been blocked by i.
    cover_board = list(after)
    cover_board[j] = -13
    cover = [after[x] for x, y in moves(cover_board, 0) if y == j]
    masses = [[] for _ in range(7)]
    for x in sources:
        bins = [0.0] * 7
        for r, p in rows[x].items():
            if r > 10 or combat(r, rank) == 2:
                continue
            if combat(r, rank) == 1:
                bins[0] += p
                # The counterattacker's departure can unblock a new railway.
                bins[3 if can_retake(cover_board, x, j, r) else 4] += p
            else:
                bins[1] += p
                if r == 10:
                    bins[2] += p
            if x in CAMPS:
                bins[5] += p
            if v.moved[x]:
                bins[6] += p
        for group, p in zip(masses, bins, strict=True):
            group.append(min(p, 1.0))
    probs = [1 - prod(1 - p for p in group) for group in masses]
    # Other immediate contacts compete for the opponent's next move.
    others = {
        (x, y)
        for x, y in replies
        if y != j and after[y] > 0 and any(2 <= r <= 10 for r in rows[x])
    }
    distant = [after[y] for _, y in others]
    hqs = {y for x, y in moves(after, 0) if x == j and y in (1, 3)}
    return [
        rank / 9,
        float(v.moved[i]),
        min(1.0, kills(v.history, i) / 3),
        min(1.0, len(cover) / 3),
        max(cover, default=0) / 10,
        float(10 in cover),
        *probs,
        min(1.0, sum(a + b for a, b in zip(*masses[:2], strict=True)) / 3),
        max(distant, default=0) / 12,
        min(1.0, len(others) / 8),
        float(12 in distant),
        float(bool(hqs)),
    ]


def can_retake(board, x, j, r):
    after = list(board)
    after[x], after[j] = 0, -r
    return any(y == j and combat(after[i], r) in (1, 3) for i, y in moves(after, 0))


@torch.no_grad()
def describe(search, v, m):
    check(v)
    if m not in v.actions or not eligible(v, m):
        raise ValueError("expected an eligible officer capture")
    evidence, rows = battle.beliefs(search, v)
    base = battle.encode(v, evidence, rows, m)
    exposure = (
        forecast()(torch.tensor([base], dtype=torch.float32)).softmax(1)[0, 1].item()
    )
    features = (*base, *context(v, m, rows))
    if len(features) != WIDTH:
        raise ValueError("wrong input size")
    return (exposure, *features)
