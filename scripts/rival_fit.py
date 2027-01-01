"""Distil masked rival actions and ranks without consulting held-out games."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from junqi.models import rival


class Table:
    def __init__(self, folder, split):
        d = torch.load(
            folder / f"{split}.pt", map_location="cpu", weights_only=True, mmap=True
        )
        self.games = d["games"]
        self.lengths = d["lengths"]
        self.meta = d["meta"].long()
        self.x = d["x"]
        self.actions = d["actions"]
        sizes = self.meta[:, 1]
        self.offset = sizes.cumsum(0) - sizes
        if (
            sizes.min() <= 0
            or self.x.shape != (int(sizes.sum()), rival.WIDTH)
            or self.actions.shape != (len(self.x), 2)
            or sum(self.lengths) != len(sizes)
            or len(self.games) != len(self.lengths)
            or len(set(self.games)) != len(self.games)
            or not ((0 <= self.meta[:, 2]) & (self.meta[:, 2] < sizes)).all()
        ):
            raise ValueError("invalid rival table")

    def batch(self, model, ids):
        m = self.meta[ids]
        sizes = m[:, 1]
        y = m[:, 2]
        cols = torch.arange(int(sizes.max()))
        mask = cols[None, :] < sizes[:, None]
        group = torch.arange(len(ids))[:, None].expand_as(mask)[mask]
        flat = (self.offset[ids, None] + cols)[mask]
        x = self.x.index_select(0, flat)
        actions = self.actions.index_select(0, flat)
        score, rank = model(x, actions, group, len(ids))
        loc = sizes.cumsum(0) - sizes + y
        logits = score.new_full(mask.shape, -torch.inf).masked_scatter(mask, score)
        return logits, rank, loc, m, x, group


def objective(table, net, ids):
    logits, ranks, loc, m, _, _ = table.batch(net, ids)
    return cross_entropy(logits, m[:, 2]) + 0.5 * cross_entropy(ranks[loc], m[:, 3])


@torch.no_grad()
def loss(data, net):
    return sum(
        float(objective(data, net, i)) * len(i)
        for i in torch.arange(len(data.meta)).split(256)
    ) / len(data.meta)


def fit(folder, mode, epochs):
    torch.manual_seed(14700)
    torch.set_num_threads(1)
    train = Table(folder, "train")
    dev = Table(folder, "dev")
    if set(train.games) & set(dev.games):
        raise ValueError("overlapping games")
    model = rival.Rival(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best, selected, weight = float("inf"), None, None
    print(mode, "train and dev positions", len(train.meta), len(dev.meta), flush=True)
    rng = torch.Generator().manual_seed(14701)
    for t in range(1, epochs + 1):
        model.train()
        for i in torch.randperm(len(train.meta), generator=rng).split(192):
            opt.zero_grad()
            value = objective(train, model, i)
            if not torch.isfinite(value):
                raise ValueError("non-finite training loss")
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        score = loss(dev, model.eval())
        if score < best:
            best, selected, weight = score, t, deepcopy(model.state_dict())
        print(t, round(score, 6), flush=True)
    if weight is None:
        raise ValueError("no valid checkpoint")
    with (folder / f"rival-{mode}.pt").open("xb") as out:
        torch.save(weight, out)
    print(mode, selected, best)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("mode", choices=rival.MODES)
    p.add_argument("--epochs", type=int, default=15)
    fit(**vars(p.parse_args()))
