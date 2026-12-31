"""Distil public winning plans without treating every unproved action as a loss."""

import argparse
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from junqi.envs.game import bucket, reconstruct
from junqi.models.finisher import features, network
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from junqi.training.storage import records, save
from scripts.finish_examples import label


def dataset(path, train):
    xs, labels, depths = [], [], []
    seen = set()
    for row in records(path):
        if set(row) != {"own", "events", "depth", "good"} or bucket(row["own"]) not in (
            range(8) if train else (8,)
        ):
            raise ValueError("wrong training split or fields")
        v = reconstruct([0] * 30 + row["own"], 0, row["events"][0][0], row["events"])
        truth = label(v)
        if (
            not truth
            or truth["depth"] != row["depth"]
            or truth["good"] != list(map(tuple, row["good"]))
        ):
            raise ValueError("uncertified positive set")
        if v in seen:
            continue
        seen.add(v)
        xs.append(features(v, supported(Evidence(v.history))))
        labels.append(torch.tensor([a in truth["good"] for a in v.actions]))
        depths.append(row["depth"])
    mask = pad_sequence(
        [torch.ones(len(x), dtype=torch.bool) for x in xs], batch_first=True
    )
    return (
        pad_sequence(xs, batch_first=True),
        mask,
        pad_sequence(labels, batch_first=True),
        torch.tensor(depths),
    )


def objective(scores, legal, good):
    # Learn the probability mass of the entire witnessed set. No W/D/L
    # target is attached to an individual move without a proof.
    if not good.any(1).all() or (good & ~legal).any():
        raise ValueError("expected a nonempty legal positive set")
    return torch.logsumexp(scores.masked_fill(~legal, -torch.inf), 1) - torch.logsumexp(
        scores.masked_fill(~good, -torch.inf), 1
    )


@torch.no_grad()
def report(net, valid):
    x, legal, good, d = valid
    scores = net(x).squeeze(-1).masked_fill(~legal, -torch.inf)
    hits = good.gather(1, scores.argsort(dim=1, descending=True, stable=True))

    def stats(mask):
        return [
            int(mask.sum()),
            int(hits[mask, 0].sum()),
            int(hits[mask, :3].any(1).sum()),
        ]

    return [stats(d == depth) for depth in (2, 3, 4)]


def fit(train, valid, out, seed, epochs):
    if out.exists() or epochs < 1:
        raise ValueError("expected a new file and positive epochs")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    x, legal, good, depth = dataset(train, True)
    val = dataset(valid, False)
    print(
        "train",
        depth.bincount().tolist(),
        "valid",
        val[-1].bincount().tolist(),
        flush=True,
    )
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    print(0, report(net, val), flush=True)
    for epoch in range(1, epochs + 1):
        total = 0
        for i in torch.randperm(len(x)).split(128):
            scores = net(x[i]).squeeze(-1)
            loss = objective(scores, legal[i], good[i])
            opt.zero_grad()
            (loss * (1 + 5 * (depth[i] > 2))).mean().backward()
            opt.step()
            total += loss.detach().sum().item()
        if epoch % 5 == 0 or epoch == epochs:
            print(epoch, round(total / len(x), 5), report(net, val), flush=True)
    save(out, net.state_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("train", "valid", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=113)
    fit(**vars(p.parse_args()))
