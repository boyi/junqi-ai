"""Calibrate an immediate hypothetical successor with complete game outcomes."""

import torch
from torch import nn

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models.leaf import GLOBAL, features
from junqi.search.evidence import combat

EXTRA = 24
WIDTH = GLOBAL + EXTRA + 1


def pressure(board, turn, quiet):
    """Contacts and approaches on one simulated board, in our coordinates."""
    flag = board.index(-12)
    doors = {flag - 1, flag + 1, flag + 5}
    legal = moves(board, 0)
    targets = {i for i, _ in legal}
    attacked = set()
    for i, j in moves(board, 1):
        if 0 < board[j] <= 10 and combat(-board[i], board[j]) in (1, 3):
            attacked.add(j)
    attack, safe, entry, opened, threaten, guards = (set() for _ in range(6))
    own = board.index(12)
    for i, j in legal:
        if j == flag:
            attack.add(i)
            if i not in attacked:
                safe.add(i)
        if j in doors and (not board[j] or combat(board[i], -board[j]) == 1):
            entry.add(i)
            opened.add(j)
        if board[j] < 0 and combat(board[i], -board[j]) == 1:
            threaten.add(j)
        if j in (own - 1, own + 1, own - 5):
            guards.add(i)
    active = [i for i, r in enumerate(board) if 0 < r <= 10 and i not in BASES]
    runners = [i for i in targets if i not in attacked]
    return list(
        map(
            float,
            (
                turn == 0,
                quiet >= 50,
                quiet >= 65,
                len(active) <= 2,
                len(targets) == 1,
                not runners,
                len(runners),
                len(targets & attacked),
                len(attack),
                len(safe),
                bool(attack) and turn == 0,
                len(entry),
                len(opened),
                len(guards),
                len(threaten),
                any(board[i] == 1 for i in entry),
                sum(board[i] == -11 for i in doors),
                sum(board[i] == 0 for i in doors),
                sum(board[i] > 0 for i in doors),
                sum(i < 15 and i in CAMPS for i in runners),
                sum(i < 10 for i in runners),
                sum(board[i] == 1 for i in runners),
                max((board[i] for i in runners if board[i] != 10), default=0),
                max((-board[i] for i in threaten if -board[i] < 10), default=0),
            ),
        )
    )


def encode(board, turn, quiet, history):
    """Only for training records or sampled armies reconstructed by Simulation."""
    x = features(board, turn, quiet, history)
    extra = [
        pressure(board, turn, quiet),
        pressure([-r for r in board[::-1]], 1 - turn, quiet),
    ]
    return [a + b for a, b in zip(x, extra, strict=True)]


@torch.no_grad()
def inputs(search, raw):
    x = raw[:, :, :-EXTRA]
    global_features = x[:, :, :GLOBAL]
    leaf, _ = search.leaf(x)
    logit = (search.outcome(global_features) + leaf) * 0.5
    return torch.cat(
        (
            global_features,
            raw[:, :, -EXTRA:],
            torch.stack((logit, -logit), dim=1).unsqueeze(-1),
        ),
        dim=-1,
    )


class Afterstate(nn.Module):
    """Shared seat encoder with an exactly antisymmetric logit correction."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.embed = nn.Sequential(nn.Linear(WIDTH, 32), nn.SiLU())
        self.readout = nn.Sequential(
            nn.Linear(64, 24), nn.SiLU(), nn.Linear(24, 1, bias=False)
        )
        nn.init.zeros_(self.readout[-1].weight)

    def forward(self, x):
        a, b = self.embed(((x - self.mean) / self.scale).clamp(-6, 6)).unbind(1)
        both = torch.stack((torch.cat((a, b), 1), torch.cat((b, a), 1)), 1)
        left, right = self.readout(both).squeeze(-1).unbind(1)
        return x[:, 0, -1] + (left - right)


def restore(state):
    net = Afterstate()
    expected = net.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("invalid afterstate critic")
    for k, t in state.items():
        if (
            not isinstance(t, torch.Tensor)
            or t.dtype != expected[k].dtype
            or t.shape != expected[k].shape
            or not torch.isfinite(t).all()
            or t.abs().max() > 1000
        ):
            raise ValueError("invalid afterstate weights")
    if state["scale"].min() < 0.01:
        raise ValueError("invalid afterstate scale")
    net.load_state_dict(state)
    return net.eval().requires_grad_(False)


@torch.no_grad()
def evaluate(search, sims):
    live = [
        encode(*s.game.get_global_state(), s.history)
        for s in sims
        if not s.game.is_terminal()
    ]
    values = iter(())
    if live:
        x = inputs(search, torch.tensor(live, dtype=torch.float32))
        values = iter(search.afterstate(x).sigmoid().tolist())
    return [
        (1 + s.game.get_rewards()[0]) / 2 if s.game.is_terminal() else next(values)
        for s in sims
    ]
