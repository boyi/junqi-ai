"""Teach the sampled continuations the actual 140 versus 061 search decisions."""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import encode
from scripts import aftermath_rows, ledger_eval, price_rows
from scripts.fit_replies import permitted


def decisions(g):
    b, f = g["board"], g["first"]
    players = [Memory(private_setup(b, i), i, f) for i in (0, 1)]
    swapped = [Memory(private_setup(b, i)[::-1], 1 - i, f ^ 1) for i in (0, 1)]
    for e in g["events"]:
        p = e[0]
        v = players[p].decision()
        if v != swapped[p].decision():
            raise ValueError("asymmetric observation")
        yield v, v.actions.index(rotate(e[1:3], p))
        for a in players:
            a.push(e)
        for a in swapped:
            a.push(reverse(e))


def pack(rows):
    views, indices = zip(*rows, strict=True)
    return encode(views, informed=True), torch.tensor(indices)


def batches(items, groups):
    buf = []
    for job in aftermath_rows.column_games.archive.prev.schedule(groups):
        g = next(items)
        if job != (g["group"], g["game"], g["board"], g["first"]):
            raise ValueError("wrong distillation split")
        for row in decisions(g):
            buf.append(row)
            if len(buf) == 192:
                yield pack(buf)
                buf.clear()
    if buf:
        yield pack(buf)


@torch.no_grad()
def measure(net, inputs):
    n = masked = hits = loss = 0
    for x, y in inputs:
        live = permitted(x, y)
        z = net(x)
        hits += int((z.argmax(1) == y).sum())
        n += len(y)
        masked += int((~live).sum())
        loss += cross_entropy(z[live], y[live], reduction="sum").item()
    print(
        "valid",
        n,
        "masked",
        masked,
        "hits",
        hits,
        "nll",
        round(loss / (n - masked), 6),
        flush=True,
    )


def run(output, paths):
    torch.set_num_threads(1)
    ledger_eval.ev.web.setup()
    actor = ledger_eval.ev.web.player.actor
    net = deepcopy(actor.search.replies)
    items = aftermath_rows.source(paths)
    train = list(batches(items, price_rows.FIT))
    print(
        "train",
        sum(len(y) for _, y in train),
        "masked",
        sum(int((~permitted(x, y)).sum()) for x, y in train),
        flush=True,
    )
    valid = list(batches(items, price_rows.VALID))
    if next(items, None) is not None:
        raise ValueError("extra games")
    measure(actor, valid)
    measure(net, valid)
    rng = torch.Generator().manual_seed(16221)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.002)
    for epoch in range(5):
        net.train()
        for k in torch.randperm(len(train), generator=rng).tolist():
            x, y = train[k]
            live = permitted(x, y)
            if not live.any():
                continue
            opt.zero_grad()
            loss = cross_entropy(net(x)[live], y[live])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        print(epoch + 1, end=" ", flush=True)
        measure(net.eval(), valid)
    with output.open("xb") as dst:
        torch.save(net.learned(), dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    run(**vars(p.parse_args()))
