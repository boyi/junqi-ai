"""An orientation score. Only antisymmetric features can change the direction."""

from dataclasses import dataclass
from math import fsum, isfinite

import numpy as np

from junqi.search import axis
from junqi.search.reflection import square

CELLS = tuple(i for i in range(30) if i % 5 < 2 and i not in (6, 16))
WIDTH = len(CELLS) * 12


def features(half):
    """Signed differences of rank indicators across the two wings."""
    if len(half) != 30 or not all(0 <= x <= 12 for x in half):
        raise ValueError("invalid private formation")
    row = [0] * WIDTH
    for j, i in enumerate(CELLS):
        a, b = half[i], half[square(i)]
        if not a or not b:
            raise ValueError("missing initial piece")
        row[12 * j + a - 1] += 1
        row[12 * j + b - 1] -= 1
    return tuple(row)


@dataclass(frozen=True)
class Score:
    common: tuple
    initiative: tuple

    def __post_init__(self):
        if any(
            len(row) != WIDTH or not all(map(isfinite, row))
            for row in (self.common, self.initiative)
        ):
            raise ValueError("invalid orientation weights")

    def value(self, half, first):
        sign = 1 - 2 * first
        return fsum(
            x * (shared + sign * start)
            for x, shared, start in zip(
                features(half), self.common, self.initiative, strict=True
            )
        )

    def __call__(self, half, first):
        v = self.value(half, first)
        return v < 0 if v else axis.right(half, first)


def fit(matches):
    """Paired ridge on zero-centred rewards. No opponent inputs at inference."""
    rows, scores = [], []
    for ours, rival, first, y in matches:
        if first not in (0, 1) or y not in (0, 0.5, 1):
            raise ValueError("invalid match")
        a, b = map(np.asarray, (features(ours), features(rival)))
        # The intercept changes sign when we exchange the two players.
        sign = 1 - 2 * first
        rows.append(np.r_[a - b, (a + b) * sign * 0.5, sign])
        scores.append(y - 0.5)
    if not rows:
        raise ValueError("no games")
    x = np.asarray(rows)
    shrink = np.eye(x.shape[1]) * 512.0
    shrink[-1, -1] = 0
    w = np.linalg.solve(x.T @ x + shrink, x.T @ scores)
    return Score(tuple(w[:WIDTH].tolist()), tuple((w[WIDTH:-1] * 0.5).tolist()))
