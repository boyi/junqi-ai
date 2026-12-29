"""Learn the score difference for sending an engineer instead of an officer."""

from torch import nn

from junqi._engine import moves
from junqi.envs.game import CAMPS
from junqi.search.evidence import turns
from junqi.search.guard import after, entrances
from junqi.search.joint import FLAGS, MINES

WIDTH = 26


def features(v, guard, officer, engineer, probs):
    """Use the same single observer for both counterfactual moves."""
    i, j = officer
    a, b = engineer
    if j != b or v.board[a] != 1 or not 4 <= v.board[i] <= 9:
        raise ValueError("expected a shared target")
    board = v.board
    rank = board[i]
    targets = guard.known[j]
    row = [
        (rank - 6) / 3,
        rank == 9,
        board.count(1) / 3,
        sum(7 <= r <= 9 for r in board) / 4,
        sum(r > 0 for r in board) / 25,
        len(guard.known) / 25,
        min(len(v.history) / 100, 2),
        j < 5,
        j in (5, 9),
        j in (6, 8),
        j == 7,
        len(targets) / 11,
        10 in targets,
        turns(a, j, {k for k, r in enumerate(board) if r}),
        sum(t == j for _, t in v.actions) / 6,
        sum(float(probs @ FLAGS[:, f].double()) for f in (1, 3) if j in entrances(f)),
    ]
    for src in (i, a):
        # Enumerate possible replies *if* the attacker survives. Use the
        # union of plausible movers, never an actual hidden recapture.
        replies = moves(after(guard.possible, src, j), 1)
        row.extend(
            [
                src in CAMPS,
                src / 60,
                sum(x == src for x, _ in v.actions) / 20,
                min(1, sum(y == j for _, y in replies) / 4),
                any(y == (a if src == i else i) for _, y in replies),
            ]
        )
    p = float(probs @ MINES[:, j].double())
    return [float(x) for x in row], max(0.0, min(1.0, p))


class Contest(nn.Module):
    """Outputs are gains conditional on a non-mine and a mine respectively."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 16), nn.SiLU(), nn.Linear(16, 2), nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)


def mix(gains, p):
    return gains[..., 0] * (1 - p) + gains[..., 1] * p
