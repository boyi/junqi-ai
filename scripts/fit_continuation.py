"""Validate paired trajectories before fitting the two frozen-encoder readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.models import regroup_value as model
from junqi.models.regroup import OPENING
from scripts import continuation_games as games
from scripts import regroup_search as search


def public_case(actor, board, first, prefix, d):
    if (
        d["t"] != len(prefix)
        or len(prefix) % 2 != first
        or not 2 <= len(prefix) < OPENING
    ):
        raise ValueError("wrong decision turn")
    view = reconstruct(private_setup(board, 0), 0, first, prefix)
    check = search.proposal(actor, view, tuple(d["moves"][0]))
    if not check or json.loads(json.dumps(check)) != {
        k: d[k] for k in ("t", "moves", "x")
    }:
        raise ValueError("decision is not reproducible from the masked prefix")
    return check["x"]


def replay(board, first, events):
    game = Game(board, first)
    for e in events:
        if game.is_terminal() or game.step(tuple(e[1:3])) != e:
            raise ValueError("incorrect event")
    return game


def reward(board, first, prefix, moves, outcomes):
    scores = []
    for m, (events, points) in zip(moves, outcomes, strict=True):
        if (
            len(events) <= len(prefix)
            or events[: len(prefix)] != prefix
            or events[len(prefix)][1:3] != m
        ):
            raise ValueError("wrong fork")
        game = replay(board, first, events)
        if not game.is_terminal() or (game.get_rewards()[0] + 1) / 2 != points:
            raise ValueError("wrong terminal return")
        scores.append(points)
    a, b = scores
    return b - a


def sample(actor, row, job):
    _n, _family, board, first = job
    if (row["n"], tuple(row["families"]), row["board"], row["first"]) != job:
        raise ValueError("unexpected train opening")
    prefix = row["prefix"]
    d = row["case"]
    if d is None:
        game = replay(board, first, prefix)
        if (
            len(prefix) > OPENING
            or (len(prefix) < OPENING and not game.is_terminal())
            or any(m in row for m in model.MODES)
        ):
            raise ValueError("incomplete screen")
        return None
    pair = public_case(actor, board, first, prefix, d)
    gains = [reward(board, first, prefix, d["moves"], row[m]) for m in model.MODES]
    return pair, gains


def learn(samples):
    pairs, gains = zip(*samples, strict=True)
    diff, sign = model.differences(model.encoder(), pairs)
    if not (sign == 1).all():
        raise ValueError("expected bomb first")
    return model.coefficients(diff, np.asarray(gains))


def disagreement(gains):
    a, b = np.asarray(gains).T
    return {
        "both_zero": int(((a == 0) & (b == 0)).sum()),
        "one_zero": int(((a == 0) ^ (b == 0)).sum()),
        "opposite": int((a * b < 0).sum()),
        "agree": int((a * b > 0).sum()),
    }


@torch.no_grad()
def train(source, trajectories, output, repeats):
    search.setup()
    jobs = list(games.schedule(source, repeats))
    with trajectories.open() as f:
        samples = [
            s
            for row, job in zip(map(json.loads, f), jobs, strict=True)
            if (s := sample(search.reserve.player.actor, row, job)) is not None
        ]
    state = learn(samples)
    gains = np.array([g for x, g in samples])
    print("screened", len(jobs), "eligible", len(samples), "net points", gains.sum(0))
    print("agreement", disagreement(gains))
    with output.open("x") as f:
        print(json.dumps(state, separators=(",", ":"), allow_nan=False), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "trajectories", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--repeats", type=int, default=5)
    train(**vars(p.parse_args()))
