"""Freeze public history features for training the placement model."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import replay
from junqi.models.inaction import evidence, restore
from junqi.training.storage import records
from scripts.crossed_pairs import identity
from scripts.posterior_examples import chunks
from scripts.shield_data import decisions, label


def init(path):
    global model
    torch.set_num_threads(1)
    model = restore(torch.load(path, map_location="cpu", weights_only=True)["choice"])


def batch(games):
    data = []
    for game in games:
        replay(game)
        for p, _, v, x, allowed, query in decisions(game):
            ll, summary = evidence(model, v.history)
            features = torch.cat((x, summary), 1)
            # Subtract the largest feasible log likelihood before casting.
            ratio = (ll - ll[allowed].max()).masked_fill(~allowed, 0)
            target = label(game["initial"], p)
            if not allowed[target]:
                raise ValueError("invalid placement")
            data.append(
                (
                    features.numpy(),
                    allowed.numpy(),
                    ratio.float().numpy(),
                    query.numpy(),
                    target,
                )
            )
    if not data:
        return None
    return tuple(np.stack(x) for x in zip(*data, strict=True))


def groups(folders, split):
    seen = set()
    paths = (folder / (split + ".jsonl") for folder in folders)
    games = chain.from_iterable(records(p) for p in paths)
    for group in chunks(games, range(8) if split == "train" else (8,)):
        for row in group:
            b = row["initial"]
            for half in (b[30:], [-v for v in reversed(b[:30])]):
                k = identity(half)
                if k in seen:
                    raise ValueError("duplicate or mirrored opening")
                seen.add(k)
        yield group


def run(choice, output, source, workers):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    with ProcessPoolExecutor(workers, initializer=init, initargs=(choice,)) as pool:
        for name, folders in (
            ("fast", [source / "mixed"]),
            ("search", [source / "search", source / "extra"]),
        ):
            for split in ("valid", "train"):
                parts = []
                for j, part in enumerate(pool.map(batch, groups(folders, split)), 1):
                    if part is not None:
                        parts.append(part)
                    if j % 32 == 0:
                        print(name, split, j, flush=True)
                if not parts:
                    raise ValueError("no training decisions")
                data = tuple(
                    torch.from_numpy(np.concatenate(xx))
                    for xx in zip(*parts, strict=True)
                )
                print(name, split, len(data[-1]), flush=True)
                torch.save(data, output / (name + "-" + split + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("choice", "output", "source"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
