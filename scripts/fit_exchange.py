"""Fit material scores on training games, reserving a separate run for diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np

from junqi.envs.game import BASES, bucket, replay
from junqi.training.storage import records


def update(counts, board, cell, delta):
    rank = board[cell]
    if rank and cell not in BASES:
        counts[abs(rank)] += delta if rank > 0 else -delta


def rows(files):
    features, outcomes = [], []
    openings = set()
    games = 0
    for source in files:
        for record in records(source):
            board = record["initial"]
            if max(bucket(board[30:]), bucket([-x for x in board[:30][::-1]])) >= 8:
                raise ValueError("expected training split")
            replay(record)
            games += 1
            openings.add(tuple(board))
            board = board.copy()
            result = (1.0, 0.0, 0.5)[record["result"][0]]
            # Score positions before the next move. Pieces locked inside HQs
            # have no mobility. The sign of column zero is side to move.
            counts = [0] * 12

            for i in range(60):
                update(counts, board, i, 1)
            for ply, (side, i, j, outcome, _, _) in enumerate(record["events"]):
                if ply and not ply % 8:
                    features.append([1 - 2 * side, *counts[1:]])
                    outcomes.append(result)
                update(counts, board, i, -1)
                if outcome != 2:
                    update(counts, board, j, -1)
                    board[j] = 0 if outcome == 3 else board[i]
                    update(counts, board, j, 1)
                board[i] = 0
    if not features:
        raise ValueError("no samples")
    return np.asarray(features, float), np.asarray(outcomes), openings, games


def fit(x, y):
    # Penalised logistic regression on red minus black, so swapping seats
    # exactly negates the log odds. Draws contribute half a point.
    coef = np.zeros(x.shape[1])
    for _ in range(15):
        p = 1 / (1 + np.exp(-x @ coef))
        h = x.T @ (x * (p * (1 - p))[:, None]) + np.eye(len(coef))
        delta = np.linalg.solve(h, x.T @ (p - y) + coef)
        coef -= delta
        if np.max(abs(delta)) < 1e-9:
            break
    return coef


def train(files, check):
    x, y, openings, n = rows(files)
    a, b, other, m = rows([check])
    if openings & other:
        raise ValueError("overlapping training and validation boards")
    coef = fit(x, y)

    def loss(z):
        return float(np.mean(np.logaddexp(0.0, z) - b * z))

    def totals(data):
        return np.column_stack((data[:, 0], data[:, 1:].sum(1)))

    return {
        "games": n,
        "positions": len(y),
        "validation_games": m,
        "validation_positions": len(b),
        "tempo": coef[0],
        "material": coef[1:].tolist(),
        "loss": loss(a @ coef),
        "count_loss": loss(totals(a) @ fit(totals(x), y)),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--check", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = train(args.files, args.check)
    with args.output.open("x") as file:
        print(json.dumps(result, indent=2), file=file)
    print(result)
