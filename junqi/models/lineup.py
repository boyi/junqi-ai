"""Estimate the relative strength of a single deployment, before seeing any opponent."""

import json
from dataclasses import dataclass
from random import SystemRandom

from junqi._engine import Game
from junqi.formation_pool import draw, mixture

RANKS = (1, 10)
SCALE = 10**7
WIDTH = 24


def mirror(h):
    return [r for i in range(0, 30, 5) for r in h[i : i + 5][::-1]]


def own_half(h):
    """Validate using a rotated copy of this half, never the real opponent."""
    if len(h) != 30 or any(type(r) is not int or not 0 <= r <= 12 for r in h):
        raise ValueError("expected one private deployment")
    Game([-r for r in reversed(h)] + list(h), 0)
    return list(h)


def piece(r):
    # Sharing strength between adjacent ranks costs fewer observations.
    return [
        int(r == 1),
        int(2 <= r <= 5),
        int(6 <= r <= 9),
        int(7 <= r <= 9),
        int(r in (8, 9)),
        int(r == 9),
        int(r == 10),
        int(r == 11),
    ]


def context(h):
    flag = h.index(12)
    other = 54 - flag
    # Reflect relative to our flag before describing its approaches.
    near = h if flag == 26 else mirror(h)
    out = piece(h[other])
    for j in (20, 21, 22, 25, 27):
        out += piece(near[j])
    out.extend(
        [
            sum(near[j] == 11 for j in (21, 25, 27)),
            int(h[other] == 1 or 7 <= h[other] <= 10),
        ]
    )
    for wing in (near, mirror(near)):
        a, b, c = wing[0], wing[5], wing[10]
        out.extend(
            [
                int(a <= 5 and b == 10),
                int(b == 10 and 7 <= c <= 9),
                int(7 <= a <= 9 and b == 10),
                int(7 <= b <= 9 and c == 10),
                int(7 <= a <= 9 and 7 <= b <= 9),
                int(7 <= b <= 9 and 7 <= c <= 9),
                int(a == 1 and b == 10),
                int(wing[1] == 1 and (b == 10 or wing[7] == 10)),
                int(wing[1] == 1 and a <= 5),
                int(wing[20] == 1 and wing[21] == 11),
            ]
        )
    return out


def encode(half, extended):
    """Left and right files share weights. All features are integer counts."""
    h = own_half(half)
    features = []
    for row in range(0, 30, 5):
        for col in range(3):
            cells = [h[row + col]]
            if col != 2:
                cells.append(h[row + 4 - col])
            if not cells[0]:  # camps
                continue
            features.extend(cells.count(r) for r in range(1, 13))
            if extended:
                for attr in zip(*(piece(r) for r in cells), strict=True):
                    features.append(sum(attr))
    if extended:
        features.extend(context(h))
    return features


@dataclass(frozen=True)
class Score:
    extended: bool
    weights: tuple[int, ...]

    def __post_init__(self):
        if (
            type(self.extended) is not bool
            or len(self.weights) != (370 if self.extended else 180)
            or any(type(x) is not int or abs(x) > SCALE for x in self.weights)
        ):
            raise ValueError("unexpected deployment model")

    def __call__(self, half):
        return sum(
            x * w
            for x, w in zip(encode(half, self.extended), self.weights, strict=True)
        )


def select(score, candidates):
    """The slate order is already random. Break ties with its first entry."""
    return max(range(len(candidates)), key=lambda i: score(candidates[i]))


@dataclass(frozen=True)
class Balanced:
    base: Score
    cost: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if len(self.cost) != len(RANKS) or any(
            len(row) != 30
            or list(row) != mirror(row)
            or any(type(v) is not int or not 0 <= v <= SCALE for v in row)
            for row in self.cost
        ):
            raise ValueError("bad or asymmetric price")

    def __call__(self, h):
        return self.base(h) - sum(
            self.cost[RANKS.index(r)][i] for i, r in enumerate(h) if r in RANKS
        )


@dataclass(frozen=True)
class Sampler:
    """Offline candidate. Supply a private random stream only for reproducible tests."""

    model: Balanced
    arms: tuple

    @classmethod
    def load(cls, config):
        d = json.loads((config / "lineup177.json").read_text())
        if d["width"] != WIDTH or d["scale"] != SCALE or tuple(d["ranks"]) != RANKS:
            raise ValueError("unexpected lineup settings")
        model = Score(d["extended"], tuple(d["weights"]))
        arms = mixture(json.loads((config / "formation121.json").read_text())["p4"])
        return cls(Balanced(model, tuple(map(tuple, d["cost"]))), arms)

    def sample(self, split="dev", *, rng=None):
        rng = SystemRandom() if rng is None else rng
        options = [draw(rng.choice(self.arms), split, rng) for _ in range(WIDTH)]
        return options[select(self.model, options)]
