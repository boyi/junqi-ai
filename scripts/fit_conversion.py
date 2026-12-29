"""Learn conditional returns of breaking a long period without combat."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.conversion import WIDTH, Conversion, features
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from junqi.training.storage import records
from scripts.crossed_pairs import identity
from scripts.habit_audit import score
from scripts.posterior_examples import chunks


def collect(games):
    data = []
    for r in games:
        replay(r)
        mem = [Memory(private_setup(r["initial"], p), p, r["first"]) for p in (0, 1)]
        for event in r["events"]:
            p, i, j, result, *_ = event
            if mem[p].quiet >= 3 and result in (1, 2, 3):
                v = mem[p].decision()
                ev = Evidence(v.history)
                x = features(v, rotate((i, j), p), result, ev, supported(ev))
                if len(x) != WIDTH:
                    raise ValueError("unexpected feature count")
                data.append((x, int(2 * score(r, p)), v.quiet))
            for m in mem:
                m.push(event)
    return data


def examples(pool, folders, split):
    allowed = range(8) if split == "train" else [8]
    data, seen = [], set()
    for folder in folders:

        def source(folder=folder):
            for batch in chunks(records(folder / f"{split}.jsonl"), allowed):
                for r in batch:
                    b = r["initial"]
                    key = tuple(
                        sorted((identity(b[30:]), identity([-x for x in b[:30][::-1]])))
                    )
                    if key in seen:
                        raise ValueError("duplicate training board")
                    seen.add(key)
                yield batch

        for batch in pool.map(collect, source()):
            data.extend(batch)
    x, y, q = map(torch.tensor, zip(*data, strict=True))
    print(
        split,
        len(seen),
        len(y),
        y.bincount(minlength=3).tolist(),
        int((q >= 12).sum()),
        flush=True,
    )
    return x, y, q


@torch.no_grad()
def metrics(net, batch):
    x, y, q = batch
    net.eval()
    z = net(x)
    prob = z.softmax(1)
    mse = ((prob[:, 2] + 0.5 * prob[:, 1]) - y * 0.5).square()
    return [
        round(float(r), 7)
        for r in (cross_entropy(z, y), mse.mean(), mse[q >= 12].mean())
    ]


def fit(net, train, valid, epochs, rate):
    x, y, _ = train
    opt = torch.optim.AdamW(net.parameters(), lr=rate)
    best, at, params = metrics(net, valid), 0, deepcopy(net.state_dict())
    print(0, *best, flush=True)
    for epoch in range(1, epochs + 1):
        net.train()
        for i in torch.randperm(len(y)).split(256):
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(x[i]), y[i])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        row = metrics(net, valid)
        print(epoch, *row, flush=True)
        if row[0] < best[0]:
            best, at, params = row, epoch, deepcopy(net.state_dict())
    print("selected", at, *best, flush=True)
    net.load_state_dict(params)


def train(source, output, *, seed, workers):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = Conversion()
    if output.exists():
        raise FileExistsError(output)
    with ProcessPoolExecutor(
        workers, initializer=torch.set_num_threads, initargs=(1,)
    ) as pool:
        for folders, epochs, rate in [
            (["mixed"], 12, 0.003),
            (["search", "extra"], 14, 0.0008),
        ]:
            paths = [source / f for f in folders]
            training = examples(pool, paths, "train")
            valid = examples(pool, paths, "valid")
            if len(paths) == 1:
                net.mean.copy_(training[0].mean(0))
                net.scale.copy_(training[0].std(0).clamp_min(0.1))
            fit(net, training, valid, epochs, rate)
    with output.open("xb") as f:
        torch.save(net.state_dict(), f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=78167)
    parser.add_argument("--workers", type=int, default=2)
    train(**vars(parser.parse_args()))
