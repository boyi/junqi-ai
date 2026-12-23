"""Fit terminal action values and calibrate raid risk from common-world trials."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from junqi.search.defences import DefenceNet, WIDTH
from junqi.training.storage import records, save


def dataset(path):
    examples, groups, seen = [], [], set()
    for row in records(path):
        key = row["source"], row["game"]
        actions = row["actions"]
        n = len(actions)
        x = torch.tensor(row["x"], dtype=torch.float32)
        y = torch.tensor(list(zip(row["scores"], row["raids"], strict=True)), dtype=torch.float32)
        if (key in seen or n < 2 or n != len(set(map(tuple, actions)))
                or x.shape != (n, WIDTH) or y.shape != (n, 2) or not torch.isfinite(x).all()
                or not set(row["scores"]) <= {0, 0.5, 1} or not set(row["raids"]) <= {0, 1}):
            raise ValueError("invalid or duplicate decision")
        seen.add(key)
        groups.append(key)
        examples.append((x, y, torch.ones(n, dtype=torch.bool)))
    if not examples:
        raise ValueError("empty training set")
    return torch.tensor(groups), tuple(pad_sequence(z, batch_first=True) for z in zip(*examples))


def loss(pred, y, mask):
    # Compare actions within a decision, without letting padding or a larger
    # legal set assign more weight to a particular game.
    weights = mask / mask.sum(1, keepdim=True)
    score, risk = (pred - y).unbind(-1)
    mean = (score * weights).sum(1, keepdim=True)
    return ((score.square() + (score - mean).square() + risk.square()) * weights).sum(1).mean()


@torch.no_grad()
def report(pred, y, mask):
    n = len(y)
    col = torch.arange(n)
    value, risk = pred.unbind(-1)
    selected = value.masked_fill(~mask, -1).argmax(1)
    return dict(
        games=n, actions=int(mask.sum()), loss=float(loss(pred, y, mask)),
        mse=((pred - y).square()[mask].mean(0)).tolist(),
        actor=y[:, 0].mean(0).tolist(), best=y[col, selected].mean(0).tolist(),
    )


def train(data, valid, seed):
    torch.manual_seed(seed)
    net = DefenceNet()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    best, state, epoch = float("inf"), None, None
    for k in range(32):
        for ids in torch.randperm(len(data[0])).split(128):
            x, y, mask = (t[ids] for t in data)
            opt.zero_grad()
            loss(net(x), y, mask).backward()
            opt.step()
        with torch.no_grad():
            err = float(loss(net(valid[0]), *valid[1:]))
            if err < best:
                best, state, epoch = err, deepcopy(net.state_dict()), k + 1
    net.load_state_dict(state)
    return net.eval(), epoch


def fit(base, labels, held, out, seeds):
    torch.set_num_threads(1)
    if out.exists() or len(set(seeds)) != len(seeds):
        raise ValueError("expected a new directory and distinct seeds")
    payload = torch.load(base, map_location="cpu", weights_only=True)
    if ("defences" in payload or not payload.get("confirm")
            or not payload.get("intercept") or "paired" not in payload):
        raise ValueError("expected a frozen 019 policy")
    groups, rows = dataset(labels)
    holdgroups, external = dataset(held)
    split = groups[:, 1] % 8 == 0
    data = tuple(t[~split] for t in rows)
    valid = tuple(t[split] for t in rows)
    panels = {"validation": valid}
    for i in holdgroups[:, 0].unique().tolist():
        panels[f"held-{i}"] = tuple(t[holdgroups[:, 0] == i] for t in external)
    if not len(data[0]) or not len(valid[0]):
        raise ValueError("missing training or validation examples")
    out.mkdir(parents=True)
    result = {"training": [len(data[0]), int(data[2].sum())], "raw": {}}
    for name, (x, y, mask) in panels.items():
        result["raw"][name] = report(x[..., [1, 0]], y, mask)
    for seed in seeds:
        model, epoch = train(data, valid, seed)
        result[seed] = {"epoch": epoch}
        for name, (x, y, mask) in panels.items():
            result[seed][name] = report(model(x), y, mask)
        save(out / f"{seed}.pt", dict(payload, defences=model.state_dict()))
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "labels", "held", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[2002, 2003, 2004])
    print(json.dumps(fit(**vars(p.parse_args())), indent=2))
