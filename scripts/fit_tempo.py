"""Train with equal update counts on teacher lines or teacher plus corrections."""

import argparse
from pathlib import Path
from random import Random

import torch
from torch.nn.functional import cross_entropy

from junqi.models import tempo
from junqi.models.policy import load_actor
from junqi.training.storage import records
from scripts.fit_entry_replies import examples
from scripts.tempo_traces import extra


def batch(actor, rows):
    views, labels, steps, branches = zip(*rows, strict=True)
    x, legal, cells = tempo.inputs(actor, views)
    quiet = [v.board[v.actions[y][1]] == 0 for v, y in zip(views, labels, strict=True)]
    return (
        x,
        legal,
        cells,
        torch.tensor(labels),
        torch.tensor(steps),
        torch.tensor(branches),
        torch.tensor(quiet),
    )


def batches(actor, folder, corrections, valid, *, width=96):
    split = "valid.jsonl" if valid else "train.jsonl"
    pending = [[], []]
    seen = set()
    for row, annotation in zip(
        records(folder / split), records(corrections / split), strict=True
    ):
        key = tuple(row["key"])
        if key in seen:
            raise ValueError("repeated sample")
        seen.add(key)
        for k, data in enumerate((examples(actor, row, valid), extra(row, annotation))):
            buf = pending[k]
            buf.extend(data)
            while len(buf) >= width:
                yield k, batch(actor, buf[:width])
                del buf[:width]
    for k, buf in enumerate(pending):
        if buf:
            yield k, batch(actor, buf)


def loss(scores, labels, cells):
    # Marginalize over all actions by a given piece or to a given destination.
    target = cells[torch.arange(len(labels)), labels]
    logp = scores.log_softmax(-1)
    grouped = logp.unsqueeze(-1).masked_fill(cells != target[:, None, :], -torch.inf)
    return cross_entropy(scores, labels) - 0.25 * grouped.logsumexp(1).sum(-1).mean()


@torch.no_grad()
def metrics(model, data):
    count = correct = total = quiet = right = 0
    for x, legal, cells, y, _, _, mask in data:
        raw = model(x, legal, cells)
        match = raw.argmax(-1) == y
        count += len(y)
        total += loss(raw, y, cells).item() * len(y)
        correct += int(match.sum())
        quiet += int(mask.sum())
        right += int((match & mask).sum())
    return total / count, correct, count, right, quiet


def train(groups, valid, augmented, *, epochs=18, seed=65031):
    teacher, corrections = groups
    if not teacher or not corrections or not valid or epochs < 1:
        raise ValueError("empty split or schedule")
    order = list(range(len(teacher) + len(corrections)))
    torch.manual_seed(seed)
    rng = Random(seed)
    model = tempo.Tempo()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    best = float("inf")
    selected = None
    for t in range(epochs):
        # Keep shuffle, optimization steps and number of rows identical.
        # Resample original examples for the equal-budget control.
        model.train()
        rng.shuffle(order)
        for idx in order:
            if idx < len(teacher):
                x, legal, cells, y, *_ = teacher[idx]
            else:
                extra_batch = corrections[idx - len(teacher)]
                draw = rng.randrange(len(teacher))
                if augmented:
                    x, legal, cells, y, *_ = extra_batch
                else:
                    n = len(extra_batch[3])
                    batch0 = teacher[draw]
                    rows = torch.arange(n) % len(batch0[3])
                    x, legal, cells, y = [a[rows] for a in batch0[:4]]
            opt.zero_grad()
            error = loss(model(x, legal, cells), y, cells)
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        model.eval()
        score, *counts = metrics(model, valid)
        print(t + 1, score, counts, flush=True)
        if score < best:
            best = score
            selected = (
                t + 1,
                {k: a.detach().clone() for k, a in model.state_dict().items()},
            )
    if selected is None:
        raise ValueError("training diverged")
    print("selected", selected[0], best, flush=True)
    return selected[1]


def run(base, folder, corrections, out):
    torch.set_num_threads(1)
    actor = load_actor(base)
    sets = []
    for valid in (False, True):
        groups = [[], []]
        for j, b in batches(actor, folder, corrections, valid):
            groups[j].append(b)
        sets.append(groups)
    out.mkdir(exist_ok=False)
    for augmented in (False, True):
        weights = train(sets[0], sets[1][0], augmented)
        name = "augmented" if augmented else "teacher"
        with (out / (name + ".pt")).open("xb") as f:
            torch.save(weights, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "folder", "corrections", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
