"""Offline control. Compare pooling before or after the nonlinear score head."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from junqi.search.paired import PairedValue
from junqi.training.fit_paired import dataset, gap, report


class PooledValue(PairedValue):
    """Same number of parameters. One shared summary for nonterminal worlds."""

    def forward(self, x):
        h = self.embed(x).mean(-3, keepdim=True)
        relative = h - h.flip(-2)
        score = self.head(torch.cat([h, relative], -1)).squeeze(-1).sigmoid()
        return torch.where(x[..., -1].bool(), x[..., -2], score).mean(-2)


def train_both(x, y, split, seed, epochs=24):
    """Paired optimization with identical starting weights and minibatches."""
    torch.manual_seed(seed)
    late = PairedValue()
    with torch.random.fork_rng(devices=[]):
        early = PooledValue()
    early.load_state_dict(late.state_dict())
    models = {"late": late, "early": early}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=0.003) for k, m in models.items()}
    train = (split == 0).nonzero().flatten()
    valid = split == 1
    if not len(train) or not valid.any() or epochs < 1:
        raise ValueError("expected train and validation data and positive epochs")
    target = y.mean(1)
    selected = {}
    for epoch in range(1, epochs + 1):
        for ids in train[torch.randperm(len(train))].split(128):
            for name, net in models.items():
                pred = net(x[ids])
                loss = (gap(pred) - gap(target[ids])).square().mean()
                loss = loss + 0.25 * (pred - target[ids]).square().mean()
                opts[name].zero_grad(set_to_none=True)
                loss.backward()
                opts[name].step()
        with torch.no_grad():
            for name, net in models.items():
                mse = (gap(net(x[valid])) - gap(target[valid])).square().mean().item()
                if name not in selected or mse < selected[name][0]:
                    selected[name] = (mse, epoch, deepcopy(net).eval())
    return selected


@torch.no_grad()
def evaluate(models, x, y):
    target = y.mean(1)
    metrics, errors = {}, {}
    for name, (_, epoch, net) in models.items():
        pred = net(x)
        metrics[name] = dict(epoch=epoch, **report(pred, target, 0.1))
        errors[name] = (gap(pred) - gap(target)).square().numpy()
    diff = errors["early"] - errors["late"]
    means = np.random.default_rng(18043).choice(diff, (5000, len(x))).mean(1)
    return dict(results=metrics, mse_diff=float(diff.mean()), ci95=np.quantile(
        means, [0.025, 0.975],
    ).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--files", nargs="+", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--test-labels", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    data = dataset(args.base, [(args.files, args.labels)], args.workers)
    frozen = {s: train_both(*data, s) for s in (1802, 1803, 1804)}
    x, y, _ = dataset(args.base, [([args.test], args.test_labels)], args.workers)
    print(json.dumps({s: evaluate(models, x, y) for s, models in frozen.items()}))
