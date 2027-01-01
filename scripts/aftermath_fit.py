"""Learn the reply and its consequences, with a separate static value baseline."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from junqi.models import aftermath as model
from scripts import price_rows
from scripts.outlast_report import schedule


class Table:
    def __init__(self, folder, part):
        d = torch.load(
            folder / f"{part}.pt", weights_only=True, mmap=True, map_location="cpu"
        )
        groups = {"fit": price_rows.FIT, "valid": price_rows.VALID}[part]
        self.keys = d["keys"]
        if self.keys != [(tag, n) for tag, n, _, _ in schedule(groups)]:
            raise ValueError("wrong split")
        self.state, self.rows, index, self.y = d["data"]
        self.size, self.chosen = index.T
        self.offset = self.size.cumsum(0) - self.size
        count = torch.tensor(d["lengths"])
        n = len(self.y)
        if (
            len(count) != len(self.keys)
            or (count < 0).any()
            or int(count.sum()) != n
            or self.state.shape != (n, model.STATIC)
            or self.y.shape != (n, 4)
            or self.rows.shape != (int(self.size.sum()), model.WIDTH)
            or index.shape != (n, 2)
            or not ((self.chosen >= 0) & (self.chosen < self.size)).all()
            or not ((self.y >= 0) & (self.y <= 1)).all()
        ):
            raise ValueError("malformed examples")
        weight = torch.repeat_interleave(count.clamp_min(1).float().reciprocal(), count)
        self.weight = weight / weight.mean()

    def batch(self, ids):
        sizes = self.size[ids]
        col = torch.arange(int(sizes.max()))
        mask = col[None, :] < sizes[:, None]
        group = torch.arange(len(ids))[:, None].expand_as(mask)[mask]
        indices = (self.offset[ids, None] + col)[mask]
        return self.state[ids], self.rows.index_select(0, indices), group, mask


def loss(data, ids, net):
    out = net(*data.batch(ids))
    y = data.y[ids]
    chosen = data.chosen[ids]
    size = data.size[ids]
    # The observed action indexes a loss, never the model's forecast.
    ix = size.cumsum(0) - size + chosen
    local = F.binary_cross_entropy_with_logits(out.local[ix], y, reduction="none")
    static = F.binary_cross_entropy_with_logits(out.static, y, reduction="none")
    direct = F.binary_cross_entropy(
        out.reply.clamp(1e-6, 1 - 1e-6), y, reduction="none"
    )
    heads = local + static + direct
    return (
        F.cross_entropy(out.logits, chosen)
        + (heads[:, 0] * data.weight[ids]).mean()
        + 0.4 * heads[:, 1:].sum(1).mean()
    )


def train(folder, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    d = Table(folder, "fit")
    net = model.Net()
    net.center.copy_(d.state.mean(0))
    net.scale.copy_(d.state.std(0, unbiased=False).clamp_min(0.25))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.025)
    for epoch in range(12):
        total = 0.0
        for ids in torch.randperm(len(d.y)).split(256):
            opt.zero_grad()
            value = loss(d, ids, net)
            if not torch.isfinite(value):
                raise ValueError("invalid objective")
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            total += float(value.detach()) * len(ids)
        print(seed, epoch + 1, round(total / len(d.y), 5), flush=True)
    with (folder / f"{seed}.pt").open("xb") as f:
        torch.save(net.state_dict(), f)


@torch.no_grad()
def evaluate(folder):
    torch.set_num_threads(1)
    d = Table(folder, "valid")
    nets = model.load(folder)
    totals = torch.zeros((3, 4), dtype=torch.float64)
    top = logloss = 0.0
    for ids in torch.arange(len(d.y)).split(256):
        x = d.batch(ids)
        outs = [net(*x) for net in nets]
        p = torch.stack([o.logits.softmax(1) for o in outs]).mean(0)
        target = d.chosen[ids]
        top += int((p.argmax(1) == target).sum())
        logloss -= float(p[torch.arange(len(ids)), target].log().sum())
        avg = torch.stack(
            [torch.stack([o.static.sigmoid(), o.uniform, o.reply]) for o in outs]
        ).mean(0)
        totals += (avg - d.y[ids]).square().sum(1)
    n = len(d.y)
    print(n, "replies", len(d.rows), "top", top / n, "nll", logloss / n)
    for name, row in zip(("static", "uniform", "reply"), totals / n, strict=True):
        print(name, *[round(v, 6) for v in row.tolist()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, choices=model.SEEDS)
    a = p.parse_args()
    if a.seed is None:
        evaluate(a.folder)
    else:
        train(a.folder, a.seed)
