"""Estimate positional terms alongside piece values on training-only machine games."""

import argparse
import json
from pathlib import Path

import numpy as np
from junqi._engine import mobility_features

from junqi.envs.game import bucket, replay
from junqi.training.storage import records
from scripts.fit_exchange import fit, update


def rows(files):
    features, outcomes, lengths = [], [], []
    openings = set()
    for source in files:
        for record in records(source):
            board = record["initial"].copy()
            if max(bucket(board[30:]), bucket([-x for x in board[:30][::-1]])) >= 8:
                raise ValueError("expected training split")
            replay(record)
            flipped = tuple(-x for x in reversed(board))
            openings.add(min(flipped, tuple(board)))
            result = (1.0, 0.0, 0.5)[record["result"][0]]
            counts = [0] * 12
            for i in range(60):
                update(counts, board, i, 1)
            n = len(features)
            phase = len(lengths) % 8 + 1
            for ply, (side, i, j, outcome, _, _) in enumerate(record["events"]):
                if ply >= phase and (ply - phase) % 8 == 0:
                    # Colour-normalised: mover positive, waiting player negative.
                    armies = mobility_features(board)
                    features.append(
                        [
                            1,
                            *((1 - 2 * side) * x for x in counts[1:]),
                            *armies[side],
                            *(-x for x in armies[1 - side]),
                        ]
                    )
                    outcomes.append(1 - result if side else result)
                update(counts, board, i, -1)
                if outcome != 2:
                    update(counts, board, j, -1)
                    board[j] = 0 if outcome == 3 else board[i]
                    update(counts, board, j, 1)
                board[i] = 0
            lengths.append(len(features) - n)
    if not features:
        raise ValueError("no positions")
    return np.asarray(features, float), np.asarray(outcomes), openings, lengths


def train(files, check):
    x, y, boards, lengths = rows(files)
    v, b, other, sizes = rows([check])
    if boards & other:
        raise ValueError("overlapping training and validation boards")

    def tied(data):
        return np.column_stack((data[:, :12], data[:, 12:24] + data[:, 24:]))

    def loss(z):
        return np.logaddexp(0.0, z) - b * z

    coef = fit(x, y)
    baseline = loss(v[:, :12] @ fit(x[:, :12], y))
    shared = fit(tied(x), y)
    common = loss(tied(v) @ shared)
    full = loss(v @ coef)

    # Average within each game before comparing, so long games do not dominate.
    def game_average(delta):
        idx = np.repeat(np.arange(len(sizes)), sizes)
        total = np.bincount(idx, weights=delta, minlength=len(sizes))
        live = np.array(sizes) > 0
        means = total[live] / np.array(sizes)[live]
        return float(means.mean())

    return {
        "games": len(lengths),
        "positions": len(y),
        "validation_games": len(sizes),
        "validation_positions": len(b),
        "loss": full.mean(),
        "material_loss": baseline.mean(),
        "shared_loss": common.mean(),
        "per_game_delta": game_average(full - baseline),
        "controls": coef[:12].tolist(),
        "weights": coef[12:].tolist(),
        "shared": shared[12:].tolist() * 2,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--check", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(train(a.files, a.check), indent=2, allow_nan=False) + "\n"
    )
