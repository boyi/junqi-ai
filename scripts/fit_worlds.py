"""One public decision contributes one paired gain, averaged across hidden armies."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models import regroup_value as model
from scripts import continuation_games as games
from scripts import fit_continuation as fit
from scripts import regroup_search as search
from scripts import world_belief as belief
from scripts import world_games as worlds
from scripts.crossed_pairs import identity


def gains(base, row, extra, seen):
    d, first, history = row["case"], row["first"], row["prefix"]
    if extra["n"] != row["n"] or len(extra["records"]) != worlds.DRAWS:
        raise ValueError("wrong decision or missing draws")
    own = private_setup(row["board"], 0)
    view = reconstruct(own, 0, first, history)
    boards = worlds.sample(base, view)
    weights = belief.behavior(base.actor, view, boards)
    result = []
    for board, record in zip(boards, extra["records"], strict=True):
        key = identity(games.halves(board)[1])
        if board != record["board"] or key in seen:
            raise ValueError("unmatched or repeated hidden army")
        seen.add(key)
        args = board, first, history, d["moves"]
        result.append([fit.reward(*args, record[name]) for name in model.MODES])
    return result, weights


def fit_means(x, draws, weights):
    if (
        draws.shape != (len(x), worlds.DRAWS, 2)
        or not np.isin(draws, [-1, -0.5, 0, 0.5, 1]).all()
    ):
        raise ValueError("invalid paired gains")
    return {
        "draws": worlds.DRAWS,
        "seed": worlds.SEED,
        "first": model.coefficients(x, draws[:, 0]),
        "mean": model.mixture(x, draws, np.full(draws.shape[:2], 1 / worlds.DRAWS)),
        "behavior": model.mixture(x, draws, weights),
    }


def leave_one_out(x, y):
    """Refit the encoder readout on other openings, including its normalization."""
    scores = np.empty_like(y, dtype=float)
    for i in range(len(x)):
        train = np.arange(len(x)) != i
        c, s, w = model.estimate(x[train], y[train])
        scores[i] = (model.design(x[[i]], c, s) @ w)[0]
    return scores


def describe(x, original, draws, weights):
    mean = draws.mean(1)
    print("per draw", fit.disagreement(draws.reshape(-1, 2)))
    print("per decision", fit.disagreement(mean))
    print(
        "changes direction across draws",
        ((draws.min(1) < 0) & (draws.max(1) > 0)).sum(0),
    )
    print("sums original / resampled", original.sum(0), mean.sum(0))
    y = original[:, 1]
    for key, target in (
        ("126", original),
        ("first", draws[:, 0]),
        ("mean", mean),
        ("behavior", (draws * weights[..., None]).sum(1)),
    ):
        pred = leave_one_out(x, target)
        for mode, q in zip(model.MODES, pred.T, strict=True):
            use = q > 0
            print(
                "held out",
                key,
                mode,
                int(use.sum()),
                float(y[use].sum()),
                round(float(np.mean((q - y) ** 2)), 5),
            )


@torch.no_grad()
def dataset(source, archive, samples):
    search.setup()
    base = search.reserve.player
    jobs = list(games.schedule(source, 5))
    seen = {identity(h) for _, _, board, _ in jobs for h in games.halves(board)}
    if len({n for n, *_ in jobs}) != len(jobs):
        raise ValueError("repeated training index")
    pairs, original, draws, weights = [], [], [], []
    with archive.open() as f, samples.open() as g:
        extras = map(json.loads, g)
        for row, job in zip(map(json.loads, f), jobs, strict=True):
            if (data := fit.sample(base.actor, row, job)) is None:
                continue
            pair, observed = data
            extra = next(extras, None)
            if not extra:
                raise ValueError("missing decision")
            scores, mass = gains(base, row, extra, seen)
            draws.append(scores)
            weights.append(mass)
            pairs.append(pair)
            original.append(observed)
        if next(extras, None) is not None:
            raise ValueError("unused decision")
    x, sign = model.differences(model.encoder(), pairs)
    if not (sign == 1).all():
        raise ValueError("first action must be the bomb")
    observed = np.asarray(original)
    old = model.coefficients(x, observed)
    if old != json.loads(model.MODEL.read_text()):
        raise ValueError("reference model changed")
    return x, observed, np.asarray(draws), np.asarray(weights)


def train(source, archive, samples, output):
    x, observed, d, w = dataset(source, archive, samples)
    state = fit_means(x, d, w)
    describe(x, observed, d, w)
    with output.open("x") as out:
        print(json.dumps(state, separators=(",", ":"), allow_nan=False), file=out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("source", "archive", "samples", "output"):
        p.add_argument(name, type=Path)
    train(**vars(p.parse_args()))
