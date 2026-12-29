"""Group by whole army pair before learning next-action likelihoods."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from junqi.models.reaction import WIDTH, Reaction
from scripts.afterstate_pairs import load


def index(data):
    meta = data["meta"].long()
    x = data["x"]
    if meta.ndim != 2 or meta.shape[1] != 6 or not len(meta):
        raise ValueError("bad metadata")
    sizes, labels = meta[:, 3:5].T
    if (sizes <= 0).any() or (labels < 0).any() or (labels >= sizes).any():
        raise ValueError("bad target")
    if x.shape != (int(sizes.sum()), WIDTH) or not torch.isfinite(x).all():
        raise ValueError("bad features")
    return meta, sizes.cumsum(0) - sizes, x


def split(meta):
    return [
        (meta[:, 0] % 5 != 0).nonzero().flatten(),
        (meta[:, 0] % 5 == 0).nonzero().flatten(),
    ]


def batch(net, indexed, ids):
    meta, offset, x = indexed
    m = meta[ids]
    count = m[:, 3]
    cols = torch.arange(int(count.max()))
    take = cols[None, :] < count[:, None]
    flat = (offset[ids, None] + cols)[take]
    logits = net(x.index_select(0, flat))
    padded = logits.new_full(take.shape, -torch.inf)
    return padded.masked_scatter(take, logits), m[:, 4]


def fit(data):
    torch.set_num_threads(1)
    torch.manual_seed(831729)
    indexed = index(data)
    train, test = split(indexed[0])
    if not len(train) or not len(test):
        raise ValueError("expected both partitions")
    net = Reaction()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    for epoch in range(12):
        total = 0.0
        for ids in train[torch.randperm(len(train))].split(384):
            opt.zero_grad()
            loss = cross_entropy(*batch(net, indexed, ids))
            loss.backward()
            opt.step()
            total += loss.item() * len(ids)
        print(epoch + 1, round(total / len(train), 6), flush=True)
    return net.eval()


@torch.no_grad()
def report(net, data):
    indexed = index(data)
    meta = indexed[0]
    for name, part in zip(("train", "held"), split(meta), strict=True):
        for k in (0, 1):
            ids = part[meta[part, 5] == k]
            if not len(ids):
                continue
            rows = []
            for ix in ids.split(512):
                z, y = batch(net, indexed, ix)
                count = meta[ix, 3].double()
                rate = (z.argmax(-1) == y).double()
                loss = cross_entropy(z.double(), y, reduction="none")
                rows.append(torch.stack([count.log(), loss, 1 / count, rate], -1))
            stats = torch.cat(rows).mean(0).tolist()
            print(name, k, len(ids), *(round(v, 6) for v in stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    source = load(a.data)
    model = fit(source)
    report(model, source)
    if a.verify:
        from scripts.search_arena import identical

        if not identical(load(a.weights), model.state_dict()):
            raise ValueError("model changed")
    else:
        with a.weights.open("xb") as f:
            torch.save(model.state_dict(), f)
