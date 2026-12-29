"""Replay both generations of paired terminal labels. Preserve the world axis."""

import argparse
from pathlib import Path
from zlib import crc32

import torch

from junqi.models.policy import load_actor
from junqi.training.storage import records
from scripts.fit_swing import collect
from scripts.repeat_preferences import verify


def identifiers(original, split, groups):
    # Windows from the same game must never cross the training folds.
    folds = []
    for i, row in enumerate(records(original / (split + ".jsonl"))):
        folds.append(crc32(str(row["key"][:2]).encode()) % 5)
    if not torch.equal(torch.unique_consecutive(groups), torch.arange(len(folds))):
        raise ValueError("inconsistent action groups")
    return torch.tensor(folds)[groups]


def prepare(base, root, original, extra, output, split):
    torch.set_num_threads(1)
    model = load_actor(base)
    x, mass, old, w, q, g = collect(model, root, original, split)
    folds = identifiers(original, split, g)
    more = torch.cat(list(verify(model, root, original, extra, split)))
    y = torch.cat((old, more), dim=1)
    if not mass[:, 1].gather(1, y[..., 0].long()).gt(0).all():
        raise ValueError("encounter outside visible support")
    # The first three columns are original, inferred and flat. The
    # additional four are two inferred followed by two flat draws.
    with output.open("xb") as f:
        torch.save([x, mass, y, w, q, g, folds], f)
    print(split, len(g.unique()), len(g), list(y.shape), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("base", "root", "original", "extra", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--split", choices=["train", "valid"], required=True)
    prepare(**vars(parser.parse_args()))
