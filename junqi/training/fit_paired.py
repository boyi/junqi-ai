"""Train and validate a comparison of two searched actions from a single view."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.paired import PairedValue, features, shortlist
from junqi.training.branches import check_game, decision
from junqi.training.storage import records, save


def encode_record(actor, rec, row):
    """Recompute candidates. The only values copied from the teacher are targets."""
    check_game(rec)
    k = row["ply"]
    if rec["game"] != row["game"] or not 0 <= k < len(rec["events"]):
        raise ValueError("mismatched decision")
    v = decision(rec, k)
    e = Evidence(v.history)
    choices = shortlist(v, probabilities(actor, v), Guard(v, e))
    if not choices or [list(a) for a, _ in choices] != row["actions"]:
        raise ValueError("actions do not match the frozen policy")
    scores = row["scores"]
    if len(scores) < 2 or any(len(s) != 2 or not set(s) <= {0, 0.5, 1} for s in scores):
        raise ValueError("expected paired terminal scores")
    rows = actor.search.distribution(e, v.history).tolist()
    return features(actor, v, e, rows, choices), torch.tensor(scores, dtype=torch.float32)


def initialize(base):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(base)


def batch(job):
    return [encode_record(actor, rec, row) for rec, row in job]


def examples(sources):
    seen = set()
    for split, (files, labels) in enumerate(sources):
        games = [list(records(path)) for path in files]
        for row in records(labels):
            source, n = row["source"], row["game"]
            if not (0 <= source < len(games) and 1 <= n <= len(games[source])):
                raise ValueError("bad source index")
            rec = games[source][n - 1]
            key = tuple(rec["initial"])
            if key in seen:
                raise ValueError("duplicate opening")
            seen.add(key)
            # One decision per game. Keep the external evaluation separate.
            yield rec, row, (2 if split else int(n % 8 == 0))


def dataset(base, sources, workers):
    rows = list(examples(sources))
    jobs = [[(g, r) for g, r, _ in rows[i:i + 16]] for i in range(0, len(rows), 16)]
    data = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(base,)) as pool:
        for i, group in enumerate(pool.map(batch, jobs), 1):
            data.extend(group)
            if i % 32 == 0 or i == len(jobs):
                print("encoded", len(data), "of", len(rows), flush=True)
    x, y = (torch.stack(col) for col in zip(*data, strict=True))
    return x, y, torch.tensor([s for _, _, s in rows])


def gap(scores):
    return scores[:, 1] - scores[:, 0]


def report(pred, target, margin):
    delta, actual = gap(pred), gap(target)
    switch = delta > margin
    benefit = actual * switch
    return dict(
        n=len(delta), mse=float((delta - actual).square().mean()),
        first=float(target[:, 0].mean()), score=float((target[:, 0] + benefit).mean()),
        changed=int(switch.sum()), better=int((benefit > 0).sum()), worse=int((benefit < 0).sum()),
        gain=float(benefit.mean()), se=float(benefit.std(unbiased=False) / len(benefit) ** 0.5),
    )


def fit(base, data, out, seed=1802, epochs=24, margin=0.1):
    if out.exists() or epochs <= 0 or not 0 <= margin <= 1:
        raise ValueError("expected a new output directory, positive epochs and valid margin")
    x, y, split = data
    if set(split.tolist()) != {0, 1, 2}:
        raise ValueError("need training, validation and independent holdout")
    torch.set_num_threads(1)
    payload = torch.load(base, map_location="cpu", weights_only=True)
    train = (split == 0).nonzero().flatten()
    valid = split == 1
    held = split == 2
    out.mkdir(parents=True)
    models, stats = {}, {}
    for mode in ("one", "multi"):
        torch.manual_seed(seed)
        net = PairedValue()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        best = float("inf")
        validation = []
        # Only training labels differ. Validation uses the same means in both arms.
        target = y[:, 0] if mode == "one" else y.mean(1)
        for epoch in range(1, epochs + 1):
            net.train()
            for ids in train[torch.randperm(len(train))].split(128):
                pred = net(x[ids])
                pair = (gap(pred) - gap(target[ids])).square().mean()
                value = (pred - target[ids]).square().mean()
                opt.zero_grad(set_to_none=True)
                (pair + 0.25 * value).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                row = report(net(x[valid]), y[valid].mean(1), margin)
            validation.append(row)
            if row["mse"] < best:
                best = row["mse"]
                save(out / (mode + ".pt"), dict(
                    payload, paired=net.state_dict(), paired_margin=margin, paired_epoch=epoch,
                ))
                models[mode] = epoch
        stats[mode] = dict(epoch=models[mode], validation=validation)

    # Freeze both models before inspecting the independent games.
    truth = y[held].mean(1)
    fixed = dict(
        same=torch.zeros_like(truth),
        short=x[held, :, :, -2].mean(1),
    )
    for mode in models:
        actor = load_actor(out / (mode + ".pt"))
        with torch.no_grad():
            fixed[mode] = actor.search.paired(x[held])
    results = {k: report(v, truth, margin) for k, v in fixed.items()}
    metrics = dict(
        seed=seed, train=len(train), validation=int(valid.sum()), worlds=y.shape[1],
        margin=margin, models=stats, held=results,
    )
    (out / "results.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(dict(epochs=models, held=results)), flush=True)
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--holdout", type=Path, required=True)
    p.add_argument("--held-labels", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, nargs="+", default=[1802])
    args = p.parse_args()
    sources = [(args.files, args.labels), ([args.holdout], args.held_labels)]
    data = dataset(args.base, sources, args.workers)
    for seed in args.seed:
        fit(args.base, data, args.out / str(seed), seed)
