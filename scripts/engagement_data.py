"""Freeze the view for every selected decision before adding any referee labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.engagement import encode
from junqi.models.policy import load_actor
from junqi.search.evidence import ORIGINS, Evidence
from junqi.training.storage import records
from scripts.posterior_examples import chunks


def init(path):
    global search
    torch.set_num_threads(1)
    search = load_actor(path).search


def contacts(row, limit):
    mem = [Memory(private_setup(row["initial"], p), p, row["first"]) for p in (0, 1)]
    samples = []
    for event in row["events"]:
        p = event[0]
        v = mem[p].decision()
        if any(v.board[j] == -13 for _, j in v.actions):
            samples.append((v, p, event))
        for m in mem:
            m.push(event)
    if limit and len(samples) > limit:
        samples = Random(61120 + row["game"]).sample(samples, limit)
    return samples


def extract(row, limit):
    replay(row)
    for v, p, event in contacts(row, limit):
        ev = Evidence(v.history, stable_sampling=True)
        x = encode(search, v, ev)
        # Neither the recorded move nor the labels enter the player input.
        taken = torch.zeros((25, 10))
        i, j = rotate(event[1:3], p)
        if j in ev.at:
            taken[ORIGINS.index(ev.at[j]), v.board[i] - 1] = 1.0
        ranks = torch.tensor(
            [(row["initial"][59 - t] if p else -row["initial"][t]) - 1 for t in ORIGINS]
        )
        if not x[torch.arange(25), ranks].all():
            raise ValueError("referee violates support")
        yield x, ranks, taken


def batch(job):
    rows, limit = job
    samples = [s for r in rows for s in extract(r, limit)]
    return tuple(torch.stack(t) for t in zip(*samples, strict=True))


def run(path, folders, out, workers, limit, count):
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    with ProcessPoolExecutor(workers, initializer=init, initargs=(path,)) as pool:
        for name, allowed in [("valid", [8]), ("train", range(8))]:

            def work(split, allowed):
                for folder in folders:
                    for i, rows in enumerate(
                        chunks(records(folder / (split + ".jsonl")), allowed)
                    ):
                        if count and i >= count:
                            break
                        for r in rows:
                            b = r["initial"]
                            k = min(tuple(b), tuple(-a for a in reversed(b)))
                            if k in seen:
                                raise ValueError("duplicate board")
                            seen.add(k)
                        for start in range(0, len(rows), 8):
                            yield rows[start : start + 8], limit

            samples = []
            for i, part in enumerate(pool.map(batch, work(name, allowed)), 1):
                if part:
                    samples.append(part)
                if i % 32 == 0:
                    print(name, i, flush=True)
            x, y, t = (torch.cat(t) for t in zip(*samples, strict=True))
            print(name, len(x), int(t.sum()), len(seen), flush=True)
            torch.save((x, y, t), out / (name + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--count", type=int, default=0)
    run(**vars(parser.parse_args()))
