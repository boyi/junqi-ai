"""Masked action distillation from archived 061 moves after public events."""

import argparse
from pathlib import Path
from random import Random

import torch
from torch.nn.functional import cross_entropy

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.models.reply_graph import Response, inputs
from scripts.after_rows import grouped


def positions(row, n):
    rng = Random(77099 + n)
    for f, r in enumerate(row["pair"]):
        hist = r["events"]
        choices = set()
        for results, count in [((3,), 2), ((0,), 2), ((1, 2), 1)]:
            group = [k for k in range(1, len(hist)) if hist[k - 1][3] in results]
            choices.update(rng.sample(group, min(count, len(group))))
        memories = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        for t, e in enumerate(hist):
            if t in choices:
                p, i, j = e[:3]
                v = memories[p].decision()
                yield v, v.actions.index(rotate((i, j), p)), hist[t - 1][3]
            for mem in memories:
                mem.push(e)


def batches(actor, paths, split):
    batch = []
    train, valid = [], []

    def save(dst):
        views, y, kind = zip(*batch, strict=True)
        dst.append(
            (inputs(actor.search.replies, views), torch.tensor(y), torch.tensor(kind))
        )
        batch.clear()

    for n, row in grouped(paths):
        if n == split and batch:
            save(train)
        for example in positions(row, n):
            batch.append(example)
            if len(batch) == 128:
                save(train if n < split else valid)
        if (n + 1) % 256 == 0:
            print("layouts", n + 1, flush=True)
    if batch:
        save(valid)
    if not train or not valid:
        raise ValueError("need disjoint layout groups")
    return train, valid


@torch.no_grad()
def evaluate(model, valid):
    masks = [[], [], []]
    for d, y, kind in valid:
        logits = model(d) if model is not None else d.baseline
        hits = logits.argmax(1) == y
        for acc, keep in zip(masks, [kind >= 0, kind == 3, kind == 0], strict=True):
            acc.append(hits[keep])
    return [
        (sum(map(len, z)), round(float(torch.cat(z).float().mean()), 5)) for z in masks
    ]


def run(base, sources, output, split, epochs):
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(9901)
    torch.set_num_threads(1)
    actor = load_actor(base)
    train, valid = batches(actor, sources, split)

    def counts(group):
        return sum(len(y) for _, y, _ in group), sum(
            int((~torch.isfinite(d.baseline[torch.arange(len(y)), y])).sum())
            for d, y, _ in group
        )

    print("all, masked label", counts(train), counts(valid))
    print("original", evaluate(None, valid), flush=True)
    rng = Random(9901)
    model = Response()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    for epoch in range(epochs):
        rng.shuffle(train)
        for d, y, _ in train:
            legal = torch.isfinite(d.baseline[torch.arange(len(y)), y])
            if not legal.any():
                continue
            loss = cross_entropy(model(d)[legal], y[legal])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
        print(epoch + 1, evaluate(model, valid), flush=True)
    with output.open("xb") as f:
        torch.save(model.state_dict(), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--split", type=int, default=3936)
    p.add_argument("--epochs", type=int, default=10)
    run(**vars(p.parse_args()))
