"""114. Search for remote approaches, even before a flag is shown."""

import json
from dataclasses import replace
from pathlib import Path

import torch

from junqi._engine import finish_line, forced_lines
from junqi.envs.game import reconstruct, rotate
from junqi.models import finisher
from junqi.search import finish
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import supported

# Separate allowances keep deep branches from starving short winning lines.
BUDGETS = ((3, 800), (4, 4500), (5, 12000))


def eligible(board):
    return board.count(-13) + board.count(-12) <= 7


def position(v):
    check(v)
    if not eligible(v.board):
        return None
    known = supported(Evidence(v.history))
    flags = [j for j in (1, 3) if 12 in known.get(j, ())]
    if len(flags) != 1 or known[flags[0]] != {12}:
        return None
    flag = flags[0]
    if any(j == flag for _, j in v.actions):
        return None
    masks = [0] * 60
    for i, ranks in known.items():
        masks[i] = sum(1 << r for r in ranks)
    return known, flag, tuple(masks)


def features(v, info):
    known, flag, _ = info
    # Only the feature extractor needs a flag marker. Keep the original
    # observation and every public event intact for the proof and replay.
    b = list(v.board)
    b[flag] = -12
    return finisher.features(replace(v, board=tuple(b)), known)


def load(path):
    w = torch.tensor(json.loads(Path(path).read_text()), dtype=torch.float32)
    if w.shape != (34,) or not torch.isfinite(w).all():
        raise ValueError("invalid breakthrough weights")
    return w


def priority(v, info, weights):
    if weights is None:
        return []
    scores = (features(v, info) @ weights).tolist()
    return [
        a
        for _, a in sorted(
            zip(scores, v.actions, strict=True), key=lambda x: (-x[0], x[1])
        )
    ]


def search(v, info, order, budgets=BUDGETS, *, retry=False, usage=None):
    """Retry only truncated searches, after every primary depth failed.

    With a full permutation, a completed failed depth already covers
    every candidate. A retry gets its own allowance. It cannot overrule
    a successful shorter or longer primary proof.
    """
    truncated = []
    masks = info[2]
    for depth, budget in budgets:
        move, spent = finish_line(v.board, masks, v.quiet, depth, order, budget)
        if usage is not None:
            usage.append(spent)
        if retry and order and spent == budget:
            truncated.append((depth, budget))
        if move is not None:
            return finish.Attack(v, move, masks, depth - 1, budget)
    if truncated:
        return search(v, info, [], truncated, usage=usage)
    return None


def opportunity(v):
    # A new deduction may unlock any rank. For already visible flags,
    # limit the extra search to positions with a mobile engineer.
    return eligible(v.board) and (
        -12 not in v.board or any(v.board[i] == 1 for i, _ in v.actions)
    )


def start(v, old, weights, *, retry=False):
    if old not in v.actions:
        raise ValueError("illegal proposal")
    check(v)
    if not opportunity(v):
        return None
    info = position(v)
    if info is None or forced_lines(v.board, info[2], v.quiet, 3)[1]:
        return None
    return search(v, info, priority(v, info, weights), retry=retry)


class BreakthroughPlayer(finish.FinishPlayer):
    """Keep each side's state separate and reset it between matches."""

    def __init__(self, base, path, weights, *, retry=False):
        super().__init__(base, path)
        self.weights = load(weights)
        self.retry = retry

    def step(self, own, side, first, events, pending=None):
        m, state = super().step(own, side, first, events, pending)
        if isinstance(pending, finish.Attack) or isinstance(state, finish.Attack):
            return m, state
        v = reconstruct(own, side, first, events)
        plan = start(v, rotate(m, side), self.weights, retry=self.retry)
        return (rotate(plan.move, side), plan) if plan else (m, state)
