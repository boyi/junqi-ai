"""PROBE-001: role of history in a one-step mine/platoon decision."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import torch

from junqi.models.policy import Inputs


@dataclass(frozen=True)
class Question:
    clue: str
    mirror: bool
    mine_at_x: bool

    @property
    def events(self):
        if self.clue == "none":
            return ()
        x, y = (8, 6) if self.mirror else (6, 8)
        i = x if self.clue == "x" else y
        return ((i, i + 5), (i + 5, i))

    def features(self, history=True):
        x, y = (8, 6) if self.mirror else (6, 8)
        moved = {i for i, _ in self.events} if history else set()
        return (float(x in moved), float(y in moved), float(self.mirror))

    def reward(self, action):
        # 0 = engineer, 1 = company commander.
        return 1 if (action == 0) == self.mine_at_x else -1


CASES = [
    Question(clue, mirror, mine)
    for clue, mirror, mine in product(("x", "y", "none"), (False, True), (False, True))
    if clue == "none" or mine == (clue == "y")
]


def weight(q):
    return 1 / (12 if q.clue == "none" else 6)


def optimum(history):
    by_visible = defaultdict(lambda: [0.0, 0.0])
    for q in CASES:
        for action in (0, 1):
            by_visible[q.features(history)][action] += weight(q) * q.reward(action)
    return sum(max(rewards) for rewards in by_visible.values())


def encode(questions, history=True):
    n = len(questions)
    return Inputs(
        torch.tensor([q.features(history) for q in questions]),
        torch.arange(2).expand(n, 2),
        torch.ones(n, 2, dtype=torch.bool),
        torch.empty(n, 0),
        torch.empty(n, 0),
    )


@torch.no_grad()
def evaluate(actor, device="cpu"):
    def exact(history):
        probs = actor(encode(CASES, history).on(device)).softmax(1).tolist()
        return sum(
            weight(q) * sum(p[j] * q.reward(j) for j in (0, 1)) for q, p in zip(CASES, probs)
        ), probs

    score, probs = exact(True)
    x, y = [
        sum(p[j] for q, p in zip(CASES, probs) if q.clue == c) / 2 for c, j in [("x", 1), ("y", 0)]
    ]
    hidden_delta = max(abs(probs[i][0] - probs[i + 1][0]) for i in (4, 6))
    none = (
        sum(
            sum(p[j] * q.reward(j) for j in (0, 1))
            for q, p in zip(CASES, probs)
            if q.clue == "none"
        )
        / 4
    )
    return dict(
        x_correct=x,
        y_correct=y,
        none_return=none,
        hidden_delta=hidden_delta,
        expected=score,
        no_history=exact(False)[0],
        optimal=optimum(True),
        blind_optimal=optimum(False),
        probabilities=probs,
    )
