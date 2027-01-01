"""Find the first divergence under left/right reflection of a fixed two-row formation."""

import argparse
import json
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import cost_trial, press_games
from scripts import reexposure_games as games

FRONT = (8, 1, 7, 1, 9, 10, 0, 2, 0, 10)


def square(i):
    return i if i < 0 else i + 4 - 2 * (i % 5)


def flip(board):
    return tuple(board[square(i)] for i in range(len(board)))


def reflected(h):
    return [
        [s, square(i), square(j), c, square(a), square(b)] for s, i, j, c, a, b in h
    ]


def action(move):
    return tuple(map(square, move))


def average(views, priors):
    left, right = views
    p = dict(zip(left.actions, priors[0], strict=True))
    q = dict(zip(map(action, right.actions), priors[1], strict=True))
    if p.keys() != q.keys():
        raise ValueError("different legal actions after reflection")
    common = {m: (p[m] + q[m]) / 2 for m in p}
    return [common[m] for m in left.actions], [common[action(m)] for m in right.actions]


def diagnose(actor, views, seat):
    def top(scores):
        moves = []
        for t, (v, dist) in enumerate(zip(views, scores, strict=True)):
            a = rotate(v.actions[dist.index(max(dist))], seat)
            moves.append(action(a) if t else a)
        return moves

    def refine(weights):
        return [
            actor.search.refine(actor, v, list(p))
            for v, p in zip(views, weights, strict=True)
        ]

    raw = [neural_prior(actor, v) for v in views]
    shared = average(views, raw)
    return {
        "network": top(raw),
        "search": top(refine(raw)),
        "shared": top(refine(shared)),
    }


@torch.no_grad()
def compare(player, g):
    # The original trajectory is a verified control. Feed only an achieved
    # prefix, updating each player's own plan independently on both boards.
    out = {"key": [g[k] for k in cost_trial.KEYS]}
    board = g["board"]
    f, h = g["first"], g["events"]
    states = [[None, None], [None, None]]
    for k, (s, i, j, *_) in enumerate(h):
        played = []
        views = []
        for t in range(2):
            own = private_setup(board, s)
            prefix = h[:k]
            if t:
                own = list(flip(own))
                prefix = reflected(prefix)
            m, states[t][s] = player.step(own, s, f, prefix, states[t][s])
            played.append(action(m) if t else tuple(m))
            views.append(reconstruct(own, s, f, prefix))
        if played[0] != (i, j):
            raise ValueError("different control")
        if played[0] != played[1]:
            return dict(
                out, k=k, seat=s, played=played, **diagnose(player.actor, views, s)
            )
    return dict(out, same=True)


def source(paths):
    offset = 0
    for split, groups in press_games.GROUPS.items():
        n = len(groups)
        for g in press_games.controls(paths[offset : offset + n], split):
            if tuple(g["board"][30:40]) in (FRONT, flip(FRONT)):
                yield g
        offset += n
    if len(paths) != offset:
        raise ValueError("wrong number of inputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    games.ev.web.setup()
    for game in source(args.paths):
        print(json.dumps(compare(games.ev.web.player, game)), flush=True)
