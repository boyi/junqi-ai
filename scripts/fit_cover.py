"""Train on counterfactual senior moves, with a held-out layout partition."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.contact import LIMIT
from junqi.models.cover import Cover, eligible, restore, roles, tokens
from junqi.models.policy import load_actor
from junqi.search.evidence import ORIGINS, Evidence
from junqi.training.storage import save
from scripts.fit_contact import jobs


def init(path):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(path)
    if actor.search.contact is None:
        raise ValueError("cover requires a contact model")


def labels(truth, rank, role):
    alive = all(
        enemy < rank for enemy, (target, _) in zip(truth, role, strict=True) if target
    )
    bomb = any(
        enemy == 10 for enemy, (_, reply) in zip(truth, role, strict=True) if reply
    )
    return alive, alive and bomb


@torch.no_grad()
def examples(r):
    b, events = r["initial"], r["events"]
    if not 0 < len(events) <= LIMIT:
        raise ValueError("bad opening length")
    replay(r, stop=len(events))
    memory = [Memory(private_setup(b, p), p, r["first"]) for p in (0, 1)]
    groups = []
    for event in events:
        p = event[0]
        v = memory[p].decision()
        ev = Evidence(v.history)
        options = []
        for m in v.actions:
            if eligible(v, m):
                mask = roles(v, ev, m)
                if any(row[1] for row in mask):
                    options.append((m, mask))
        if options:
            net = actor.search
            pred = net.distribution(ev, v.history).tolist()
            x, _ = tokens(v, ev, pred, net.contact)
            # Only now look up labels and the indicator for the actually played action.
            truth = [b[59 - t] if p else -b[t] for t in ORIGINS]
            actual = rotate(event[1:3], p)
            rows, masks = [], []
            for m, mask in options:
                rank = v.board[m[0]]
                rows.append((rank, *labels(truth, rank, mask), m == actual))
                masks.append(mask)
            groups.append(
                (x.numpy(), np.asarray(rows, np.int8), np.asarray(masks, np.int8))
            )
        for mem in memory:
            mem.push(event)
    return groups


def pack(groups):
    if not groups:
        raise ValueError("no senior moves")
    x, rows, masks = zip(*groups, strict=True)
    idx = np.repeat(np.arange(len(x)), [len(g) for g in rows])
    data = torch.from_numpy(np.concatenate(rows))
    return (
        torch.from_numpy(np.stack(x)),
        torch.from_numpy(idx),
        torch.from_numpy(np.concatenate(masks)).float(),
        data,
    )


def batch(net, data, idx):
    x, view, mask, rows = data
    target = rows[idx]
    return net(x[view[idx]], mask[idx], target[:, 0]), target[:, 1:].float()


@torch.no_grad()
def evaluate(net, data):
    out = [batch(net, data, idx) for idx in torch.arange(len(data[1])).split(512)]
    pred, y = [torch.cat(cols) for cols in zip(*out, strict=True)]
    prob = pred.prod(1)
    alive, bomb, played = y.unbind(1)
    results = {}
    for k, idx in (("all", played >= 0), ("played", played > 0)):
        if not idx.any():
            raise ValueError("no played senior moves")
        results[k] = {
            "n": int(idx.sum()),
            "rate": float(bomb[idx].mean()),
            "predicted": float(prob[idx].mean()),
            "brier": float((prob[idx] - bomb[idx]).square().mean()),
            "survival": float((pred[idx, 0] - alive[idx]).square().mean()),
        }
    return results


def train(data, valid, epochs):
    torch.manual_seed(59102)
    net = Cover()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    best = float("inf")
    for epoch in range(epochs + 1):
        if epoch:
            for idx in torch.randperm(len(data[1])).split(384):
                pred, labels = batch(net, data, idx)
                alive, bomb, _ = labels.unbind(1)
                loss = F.binary_cross_entropy(pred[:, 0], alive)
                conditional = F.binary_cross_entropy(pred[:, 1], bomb, reduction="none")
                loss = loss + (conditional * alive).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
        result = evaluate(net, valid)
        print(json.dumps(dict(epoch=epoch, **result)), flush=True)
        value = sum(s["brier"] + 0.25 * s["survival"] for s in result.values())
        if value < best:
            best, step = value, epoch
            chosen = {k: v.clone() for k, v in net.state_dict().items()}
    print("selected", step, flush=True)
    return restore(chosen)


def run(data, base, out, workers, epochs):
    if out.exists() or epochs < 1:
        raise ValueError("expected fresh output and positive epochs")
    torch.set_num_threads(1)
    splits, seen = [], set()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(base,)) as pool:
        for name, allowed in (("train", range(8)), ("valid", [8])):
            items = jobs(data / (name + ".jsonl"), allowed, seen)
            groups = [
                g for rows in pool.map(examples, items, chunksize=4) for g in rows
            ]
            splits.append(pack(groups))
            print(name, len(groups), len(splits[-1][1]), flush=True)
    save(out, train(*splits, epochs).state_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("data", "base", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=16)
    run(**vars(p.parse_args()))
