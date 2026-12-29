"""Freeze the visible staging decision before attaching two-ply referee outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, bucket, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.models.staging import LIMIT, TYPES, features, targets
from junqi.search.evidence import ORIGINS, Evidence
from junqi.training.storage import records


def label(v, move, replies, initial, side):
    """The token may itself have moved in the reply before the bomb strikes."""
    cells = Evidence(v.history).at.copy()
    for k, event in enumerate(replies[:2]):
        i, j = rotate(event[1:3], side)
        if not k:
            token = cells.pop(i)
            if j != move[1]:
                if event[3] in (0, 1, 4):
                    cells[j] = token
                continue
        elif i == move[1] and event[3]:
            token = cells[j]
        else:
            break
        if k and event[3] == 4:
            # Taking the flag ends play without detonating the bomb.
            return 0
        if event[3] != 3:
            raise ValueError("a bomb must trade")
        rank = initial[59 - token] if side else -initial[token]
        kind = k if 1 <= rank <= 4 else 2 if 7 <= rank <= 9 else 3
        return 1 + ORIGINS.index(token) * TYPES + kind
    return 0


def examples(row):
    replay(row)
    mem = [Memory(private_setup(row["initial"], p), p, row["first"]) for p in (0, 1)]
    for t, e in enumerate(row["events"][:LIMIT]):
        p = e[0]
        if not e[3]:
            v = mem[p].decision()
            m = rotate(e[1:3], p)
            if targets(v, m):
                yield t, p, v, m
        for h in mem:
            h.push(e)


def extract(row):
    for t, p, v, m in examples(row):
        x = features(search, v, m)
        y = label(v, m, row["events"][t + 1 : t + 3], row["initial"], p)
        if y and (
            not x[(y - 1) // TYPES, 0]
            or ((y - 1) % TYPES == 0 and not x[(y - 1) // TYPES, 2])
        ):
            raise ValueError("label outside support")
        yield x, y


def setup(path):
    global search
    torch.set_num_threads(1)
    search = load_actor(path).search


def batch(rows):
    data = [example for r in rows for example in extract(r)]
    if data:
        x, y = zip(*data, strict=True)
        return torch.stack(x), torch.tensor(y)


def canonical(board):
    b = tuple(board)
    other = tuple(-a for a in reversed(b))

    def mirror(v):
        return tuple(a for k in range(0, 60, 5) for a in v[k : k + 5][::-1])

    return min(b, other, mirror(b), mirror(other))


def run(path, fast, games, out, workers):
    out.mkdir()
    seen = set()
    torch.set_num_threads(1)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(path,)) as pool:
        for split, source, mode in [
            ("train", games, "train"),
            ("valid", games, "valid"),
            ("fast", fast, "train"),
        ]:
            rows = list(records(source / (mode + ".jsonl")))
            allowed = range(8) if mode == "train" else (8,)
            for row in rows:
                b = row["initial"]
                key = canonical(b)
                if (
                    key in seen
                    or bucket(b[30:]) not in allowed
                    or bucket([-a for a in b[:30][::-1]]) not in allowed
                ):
                    raise ValueError("duplicate layout or incorrect partition")
                seen.add(key)
            parts = []
            for p in pool.map(
                batch, [rows[i : i + 32] for i in range(0, len(rows), 32)]
            ):
                if p:
                    parts.append(p)
            x, y = (torch.cat(items) for items in zip(*parts, strict=True))
            with (out / (split + ".pt")).open("xb") as f:
                torch.save((x, y), f)
            print(
                split,
                len(rows),
                len(y),
                torch.bincount(torch.where(y > 0, (y - 1) % TYPES + 1, 0)).tolist(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("path", "fast", "games", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
