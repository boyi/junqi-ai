"""Offline diagnostic of masked imitation and depth. Never used by an agent."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from junqi.models.policy import load_actor, networks
from junqi.training.storage import records
from scripts.rollout_prefix import (
    LENGTHS,
    batch,
    chunked,
    decisions,
    finish,
    lines,
    prefix,
)
from scripts.search_arena import identical

STUDENTS = ("informed", "legal")


def examples(items):
    stream = (x for item in items for x in decisions(item))
    for group in chunked(stream, 128):
        keys, views, labels = zip(*group, strict=True)
        data, legal = batch(views)
        yield data, legal, torch.tensor(labels), torch.tensor([k[2] for k in keys])


def eligible(mask, labels):
    return mask.gather(1, labels[:, None]).squeeze(1)


def learn(actor, items):
    batches = list(examples(items))
    total = sum(len(targets) for _, _, targets, _ in batches)
    print("training visits", total)
    models = {}
    for name in STUDENTS:
        model, _ = networks("informed")
        model.load_state_dict(actor.state_dict())
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        rng = torch.Generator().manual_seed(86079)
        for epoch in range(6):
            count = 0
            loss = 0
            for i in torch.randperm(len(batches), generator=rng).tolist():
                data, legal, targets, _ = batches[i]
                if name == "legal":
                    data = data._replace(mask=legal)
                use = eligible(data.mask, targets)
                if not use.any():
                    continue
                opt.zero_grad()
                error = F.cross_entropy(model(data)[use], targets[use])
                error.backward()
                opt.step()
                count += int(use.sum())
                loss += error.item() * int(use.sum())
            print(name, epoch + 1, count, round(loss / count, 7))
        models[name] = model.eval()
    return models


@torch.no_grad()
def agreement(actors, valid):
    counts = {}
    for data, legal, labels, turns in examples(valid):
        for name, (actor, all_legal) in actors.items():
            inputs = data._replace(mask=legal) if all_legal else data
            allowed = eligible(inputs.mask, labels)
            matches = actor(inputs).argmax(1) == labels
            for part, use in (
                ("reply", turns == 1),
                ("next", turns == 2),
                ("overall", turns > 0),
            ):
                c = counts.setdefault((name, part), np.zeros(3, dtype=int))
                c += [int(use.sum()), int(allowed[use].sum()), int(matches[use].sum())]
    for k, (n, a, h) in counts.items():
        print(*k, n, a, h, round(a / n, 6), round(h / n, 6))


def predict(group, actor, depth, legal=False):
    sims = [prefix(it, b, depth) for it in group for b in range(2)]
    alive = [not sim.game.is_terminal() for sim in sims]
    scores = finish(actor, sims, legal=legal)
    for k in range(0, len(scores), 2):
        yield {"scores": scores[k : k + 2], "live": all(alive[k : k + 2])}


def evaluate(actors, items, observed):
    entries = []
    modes = {str(d): (*actors["frozen"], d) for d in LENGTHS}
    modes.update({k: (*v, 0) for k, v in actors.items() if k != "frozen"})
    for group in chunked(items, 8):
        predictions = {
            k: list(predict(group, a, d, mask)) for k, (a, mask, d) in modes.items()
        }
        for i, item in enumerate(group):
            label = next(observed)
            preds = {k: v[i] for k, v in predictions.items()}
            if label["key"] != item[0] or label["observed"] != preds["0"]["scores"]:
                raise ValueError("different reference rollout")
            entries.append(
                {
                    "key": item[0],
                    "truth": [z["score"] for z in item[3]],
                    "predictions": preds,
                }
            )
        if len(entries) % 80 == 0:
            print("positions", len(entries))
    if next(observed, None) is not None:
        raise ValueError("unused reference")
    return entries


def metrics(entries):
    for name in entries[0]["predictions"]:
        for live in [False, True]:
            pairs = [
                (row["truth"], row["predictions"][name]["scores"])
                for row in entries
                if not live or row["predictions"][name]["live"]
            ]
            if not pairs:
                continue
            y, x = np.diff(np.asarray(pairs), axis=2).squeeze(2).T
            r = float(np.corrcoef(y, x)[0, 1]) if np.std(x) and np.std(y) else None
            print(
                name,
                "live" if live else "all",
                len(x),
                round(r, 6) if r is not None else None,
                round(float(np.mean((x - y) ** 2)), 6),
                int((x > 0).sum()),
                float(y[x > 0].sum()),
            )


def run(folder, root, verify):
    torch.set_num_threads(1)
    torch.manual_seed(86079)
    actor = load_actor(root / "061.pt")
    trained = learn(actor, lines(folder, "fit"))
    payload = {k: a.state_dict() for k, a in trained.items()}
    path = root / "student086.pt"
    if verify:
        if not identical(payload, torch.load(path, weights_only=True)):
            raise ValueError("different students")
    else:
        with path.open("xb") as out:
            torch.save(payload, out)
    actors = {
        "frozen": (actor, False),
        "unmasked": (actor, True),
        "informed": (trained["informed"], False),
        "legal": (trained["legal"], True),
    }
    valid = list(lines(folder, "valid"))
    agreement(actors, valid)
    entries = evaluate(actors, valid, records(folder / "valid-labels.jsonl"))
    path = folder / "horizon.jsonl"
    if verify:
        if entries != list(records(path)):
            raise ValueError("different endpoints")
    else:
        with path.open("x") as f:
            for row in entries:
                print(json.dumps(row), file=f)
    metrics(entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify", action="store_true")
    opts = parser.parse_args()
    run(opts.folder, opts.root, opts.verify)
