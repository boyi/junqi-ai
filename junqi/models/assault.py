"""123. Estimate the return of delaying a high officer's flag attack."""

from math import log

import torch

from junqi.envs.game import CAMPS
from junqi.models.choice_belief import distribution
from junqi.search.guard import entrances
from junqi.search.joint import FLAGS, MINES
from junqi.search.paired_reply import check

GATES = entrances(1) | entrances(3)


def attack(v, move):
    i, j = move
    if j not in GATES or not 7 <= v.board[i] <= 9 or v.board[j] != -13:
        return False
    return -12 not in v.board or j in entrances(v.board.index(-12))


def candidates(v, prior):
    """A finite choice set fixed before either continuation. Preserve forced moves."""
    check(v)
    if len(v.actions) != len(prior):
        raise ValueError("incompatible prior")
    order = sorted(range(len(prior)), key=lambda i: -prior[i])
    a = order[0]
    if not attack(v, v.actions[a]) or any(v.board[j] == -12 for _, j in v.actions):
        return None
    # Avoid a second near-identical gamble on another unrevealed rear piece.
    for b in order[1:]:
        if prior[b] <= 0:
            break
        i, j = v.actions[b]
        if j < 10 and v.board[j] == -13 and not v.moved[j] and 2 <= v.board[i] <= 9:
            continue
        return a, b
    return None


def distance(i, j):
    return abs(i // 5 - j // 5) + abs(i % 5 - j % 5)


@torch.no_grad()
def inputs(v, prior, pair, nets):
    """All probabilities and features refer to the position before either move."""
    check(v)
    a, b = pair
    i, j = v.actions[a]
    u, w = v.actions[b]
    board = v.board
    layout = distribution(nets, v.history)
    mines = (layout @ MINES.double()).tolist()
    flags = (layout @ FLAGS.double()).tolist()
    near = [h for h in (1, 3) if j in entrances(h)]
    flag = sum(flags[h] for h in near)
    mine = 0.0 if v.moved[j] else mines[j]
    allies = {x for x, y in v.actions if y == j and x != i}
    engineers = [x for x, r in enumerate(board) if r == 1]
    own = entrances(board.index(12))
    return [
        mine,
        flag,
        v.moved[j],
        1 in (board[x] for x in allies),
        min(len(allies), 3) / 3,
        min((distance(x, j) for x in engineers), default=14) / 14,
        len(engineers) / 3,
        -12 in board,
        j < 5,
        j == 2,
        any(h[5] >= 0 for h in v.history),
        board[i] == 9,
        board[i] == 8,
        u == i,
        w == j,
        board[u] == 1,
        board[u] == 10,
        board[u] / 10,
        board[w] < 0,
        v.moved[w],
        w in CAMPS,
        w in GATES,
        w in own,
        w < 30,
        distance(w, j) / 14,
        (distance(u, j) - distance(w, j)) / 14,
        mines[w] if w < 10 and board[w] == -13 and not v.moved[w] else 0.0,
        sum(board[x] == 11 for x in own) / 3,
        sum(r >= 7 and r <= 9 for r in board) / 4,
        sum(r < 0 for r in board) / 25,
        sum(r > 0 for r in board) / 25,
        sum(r < 0 for r in board[30:]) / 10,
        sum(r > 0 for r in board[:30]) / 10,
        v.quiet / 70,
        min(len(v.history), 160) / 160,
        prior[a],
        prior[b],
        min(12, log(prior[a] / prior[b])) / 12,
    ]


WIDTH = 38


class Advantage(torch.nn.Module):
    """Predict capture survival and the value of waiting conditional on contact."""

    def __init__(self):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Linear(WIDTH, 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, 16),
            torch.nn.SiLU(),
            torch.nn.Linear(16, 3),
        )

    def forward(self, x):
        outcome, lost, won = self.body(x).unbind(-1)
        lost, won = lost.tanh(), won.tanh()
        delta = torch.lerp(lost, won, outcome.sigmoid())
        return delta, outcome, lost, won

    def objective(self, x, reward, survives):
        delta, logit, lost, won = self(x)
        conditional = torch.where(survives.bool(), won, lost)
        f = torch.nn.functional
        return (
            f.mse_loss(delta, reward)
            + 0.5 * f.mse_loss(conditional, reward)
            + 0.1 * f.binary_cross_entropy_with_logits(logit, survives)
        )


def restore(state):
    with torch.random.fork_rng(devices=[]):
        net = Advantage()
        net.load_state_dict({name: torch.tensor(v) for name, v in state.items()})
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            raise ValueError("nonfinite weights")
        return net.eval()


@torch.no_grad()
def choose(v, prior, nets, net):
    """Return the chosen index and whether the policy faced an actual choice."""
    pair = candidates(v, prior)
    if not pair:
        return prior.index(max(prior)), False
    score = net(torch.tensor(inputs(v, prior, pair, nets), dtype=torch.float32))[0]
    return pair[int(score.item() > 0)], True
