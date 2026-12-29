"""Distil the teacher's move conditional on whether it attacks the last mover."""

import argparse
from pathlib import Path
from random import Random

import torch
from torch.nn.functional import cross_entropy

from junqi.models.breadth import Conditional, contact_mask
from junqi.models.policy import load_actor
from junqi.training.storage import records
from scripts.fit_entry_replies import examples
from scripts.sampling_replay import observe


def decisions(actor, folder, split, seen):
    for key, row in enumerate(records(folder / (split + ".jsonl"))):
        view = observe(row["view"])
        if view in seen:
            raise ValueError("repeated source decision")
        seen.add(view)
        for v, y, ply, branch in examples(actor, row, split == "valid"):
            if ply == 2:
                yield key, v, y, branch


@torch.no_grad()
def batch(actor, rows):
    _, views, labels, _ = zip(*rows, strict=True)
    student = actor.search.entry_replies
    features = student.features(actor, views)
    x, legal, _ = features
    groups = contact_mask(views, legal)
    y = torch.tensor(labels)
    mask = legal & (groups == groups.gather(1, y[:, None]))
    return x, student(*features), mask, y


def batches(actor, rows):
    for i in range(0, len(rows), 96):
        x, logits, mask, y = batch(actor, rows[i : i + 96])
        active = mask.sum(1) > 1
        if active.any():
            yield x[active], logits[active], mask[active], y[active]


def dataset(actor, folder):
    seen = set()
    train = list(decisions(actor, folder, "train", seen))
    valid = list(decisions(actor, folder, "valid", seen))
    return [
        list(batches(actor, rows))
        for rows in (
            train,
            [r for r in valid if r[0] % 2 == 0],
            [r for r in valid if r[0] % 2],
        )
    ]


@torch.no_grad()
def metrics(net, data):
    count = correct = 0
    loss = 0.0
    for x, scores, mask, y in data:
        pred = net(x, scores, mask)
        loss += cross_entropy(pred, y, reduction="sum").item()
        correct += int((pred.argmax(-1) == y).sum())
        count += len(y)
    if not count:
        raise ValueError("no within-group decisions")
    return loss / count, correct, count


def fit(train, valid, epochs=24):
    if not train or epochs < 0:
        raise ValueError("invalid training inputs")
    rng = Random(68103)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(68103)
        net = Conditional()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
    order = list(range(len(train)))
    best = float("inf")
    chosen = None
    for epoch in range(epochs + 1):
        if epoch:
            rng.shuffle(order)
            for k in order:
                x, scores, mask, y = train[k]
                opt.zero_grad()
                loss = cross_entropy(net(x, scores, mask), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
        stats = metrics(net, valid)
        print("tune", epoch, *stats, flush=True)
        if stats[0] < best:
            best = stats[0]
            chosen = epoch, {k: v.clone() for k, v in net.state_dict().items()}
    if chosen is None:
        raise ValueError("invalid validation loss")
    return chosen


def run(parent, folder, out):
    from scripts.breadth_pairs import build

    torch.set_num_threads(1)
    actor = load_actor(parent)
    if (
        actor.search.breadth is not None
        or not actor.search.recapture
        or actor.search.recapture[0] != "average"
    ):
        raise ValueError("expected 067")
    train, tune, held = dataset(actor, folder)
    net = Conditional()
    for name, data in zip(("train", "tune", "held"), (train, tune, held), strict=True):
        print(name, "original", *metrics(net, data), flush=True)
    epoch, state = fit(train, tune)
    net.load_state_dict(state)
    print("chosen", epoch)
    print("train", *metrics(net, train))
    print("held", *metrics(net, held))
    out.mkdir()
    build(parent, out / "068P.pt", "prior")
    build(parent, out / "068.pt", "learned", state)
    build(parent, out / "068S.pt", "guarded", state)
    build(parent, out / "068J.pt", "stable", state)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("parent", "folder", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
