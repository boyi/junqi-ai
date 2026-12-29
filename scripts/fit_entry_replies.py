"""Fit a legal-action policy to the masked three-ply search continuations."""

import argparse
import json
from pathlib import Path
from random import Random

import torch
from torch.nn.functional import cross_entropy

from junqi.envs.game import bucket, rotate
from junqi.models.contrast import SAMPLES, worlds
from junqi.models.entry_replies import EntryReplies, inputs
from junqi.models.policy import encode, load_actor
from junqi.search.guard import entrances
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.sampling_replay import observe


def examples(actor, row, valid):
    """Validate the sampled armies and the transcript before using any label."""
    v = observe(row["view"])
    if bucket(row["view"]["own"]) not in ([8] if valid else range(8)):
        raise ValueError("wrong dataset split")
    draws = row["draws"]
    count = len(draws) // 2
    if not 1 <= count <= SAMPLES or len(draws) != 2 * count:
        raise ValueError("unpaired arms")
    expected = (
        pair for k, pair in enumerate(worlds(actor.search, v)) if k % SAMPLES < count
    )
    for draw, (source, board) in zip(draws, expected, strict=True):
        if draw["source"] != source or draw["army"] != board[:30]:
            raise ValueError("draw does not match sampled army")
        for branch, (m, events) in enumerate(
            zip(row["moves"], draw["lines"], strict=True)
        ):
            sim = Simulation(board, v.history)
            if sim.decision() != v or len(events) not in range(1, 5):
                raise ValueError("incompatible prefix")
            sim.move(tuple(m))
            if tuple(events[0]) != sim.prefix[0]:
                raise ValueError("wrong first action")
            for ply, e in enumerate(events[1:], 2):
                if sim.game.is_terminal():
                    raise ValueError("continuation after terminal")
                view = sim.decision()
                move = rotate(e[1:3], e[0])
                target = view.actions.index(move)
                sim.move(move)
                if sim.prefix[-1] != tuple(e):
                    raise ValueError("wrong battle record")
                yield view, target, ply, branch
            if not sim.game.is_terminal() and len(events) != 4:
                raise ValueError("truncated continuation")


@torch.no_grad()
def batch(actor, rows):
    views, labels, steps, branches = zip(*rows, strict=True)
    x, legal = inputs(actor, views)
    old = encode(views, informed=True)
    replies, fast = actor.search.replies(old).tolist(), actor(old).tolist()
    prior = []
    contact = torch.zeros_like(legal)
    for i, v in enumerate(views):
        flag = entrances(v.board.index(12))
        scores = fast[i] if steps[i] == 4 else replies[i]

        def key(k, v=v, flag=flag, scores=scores):
            j = v.actions[k][1]
            return v.board[j] == -12, j in flag and v.board[j] < 0, scores[k]

        prior.append(max(range(len(v.actions)), key=key))
        last = v.history[-1][2]
        if v.board[last] < 0:
            contact[i, : len(v.actions)] = old.actions[i, : len(v.actions), 1] == last
    return (
        x,
        legal,
        contact,
        torch.tensor(labels),
        torch.tensor(prior),
        torch.tensor(steps),
        torch.tensor(branches),
    )


def batches(actor, source, valid, width=96):
    buf = []
    seen = set()
    for row in source:
        key = tuple(row["key"])
        if key in seen or len(row["moves"]) != 2 or row["moves"][0] == row["moves"][1]:
            raise ValueError("invalid or repeated entry")
        seen.add(key)
        buf.extend(examples(actor, row, valid))
        while len(buf) >= width:
            yield batch(actor, buf[:width])
            del buf[:width]
    if buf:
        yield batch(actor, buf)


def loss(scores, target, contact):
    ce = cross_entropy(scores, target)
    offered = (scores.softmax(-1) * contact).sum(-1)
    truth = contact.gather(1, target[:, None]).squeeze(1).float()
    return ce, (offered - truth).square().mean()


@torch.no_grad()
def metrics(student, data):
    part = []
    for x, legal, contact, y, old, steps, branches in data:
        scores = student(x, legal)
        hit = scores.argmax(1)
        a, b = loss(scores, y, contact)
        offered = contact.gather(1, y[:, None]).squeeze(1)
        pred = contact.gather(1, hit[:, None]).squeeze(1)
        base = contact.gather(1, old[:, None]).squeeze(1)
        part.append(
            torch.stack(
                [
                    steps,
                    branches,
                    hit == y,
                    old == y,
                    offered,
                    pred,
                    base,
                    torch.ones_like(steps) * a,
                    torch.ones_like(steps) * b,
                ],
                dim=1,
            )
        )
    rows = torch.cat(part)
    ce, contact = rows[:, 7:].double().mean(0).tolist()
    results = {"n": len(rows), "ce": ce, "contact": contact}
    for step in range(2, 5):
        for j in range(2):
            g = rows[(rows[:, 0] == step) & (rows[:, 1] == j)]
            results[f"{step}-{j}"] = [len(g), *g[:, 2:7].sum(0).int().tolist()]
    return ce + 0.5 * contact, results


def fit(train, valid, *, local=False, epochs=20, seed=64041):
    if not train or not valid or epochs < 1:
        raise ValueError("empty split or schedule")
    torch.manual_seed(seed)
    rng = Random(seed)
    model = EntryReplies(local=local)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    best = float("inf")
    selected = None
    order = list(range(len(train)))
    for t in range(epochs):
        rng.shuffle(order)
        model.train()
        for k in order:
            x, legal, contact, y, *_ = train[k]
            opt.zero_grad()
            ce, extra = loss(model(x, legal), y, contact)
            (ce + 0.5 * extra).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        error, values = metrics(model.eval(), valid)
        print("epoch", t + 1, error, json.dumps(values), flush=True)
        if error < best:
            best = error
            selected = (
                t + 1,
                {k: v.detach().clone() for k, v in model.state_dict().items()},
            )
    if selected is None:
        raise ValueError("no finite validation score")
    n, state = selected
    print("selected", n, best, flush=True)
    return {"local": local, "state": state}


def run(base, folder, out):
    torch.set_num_threads(1)
    actor = load_actor(base)
    sets = [
        list(batches(actor, records(folder / (split + ".jsonl")), split == "valid"))
        for split in ("train", "valid")
    ]
    out.mkdir(exist_ok=False)
    for local in (False, True):
        label = "local" if local else "routes"
        print(label, flush=True)
        with (out / (label + ".pt")).open("xb") as f:
            torch.save(fit(*sets, local=local), f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "folder", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
