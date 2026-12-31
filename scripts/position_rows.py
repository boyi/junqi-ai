"""Sample complete 061 self-play games without exposing future events to the encoder."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.position_value import WIDTH, features
from scripts.after_rows import grouped
from scripts.habit_audit import score


def examples(job, *, contacts=False):
    n, row = job
    out = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        pending = []
        for t, e in enumerate(r["events"]):
            p, i, j, k, *_ = e
            for m in mem:
                m.push(e)
            if (
                bool(k) == contacts
                and t + 1 < len(r["events"])
                and (t + n + f) % 3 == 0
            ):
                m = mem[p]
                x = features(m.board[::-1] if p else m.board, m.history, m.quiet)
                pending.append((p, t, rotate((i, j), p), x))
        for p, t, move, x in pending:
            losses = sum(
                7 <= rank <= 9 and result in (3, 1 if away else 2)
                for away, _, _, result, rank, *_ in mem[p].history[t + 1 : t + 17]
            )
            out.append((n, f, p, t, *move, score(r, p), losses, *x))
    return out


def build(sources, output, workers, contacts=False):
    if output.exists():
        raise FileExistsError(output)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for n, part in enumerate(
            pool.map(
                partial(examples, contacts=contacts), grouped(sources), chunksize=8
            ),
            1,
        ):
            rows.extend(part)
            if n % 256 == 0:
                print(n, len(rows), flush=True)
    if not rows or any(len(r) != WIDTH + 8 for r in rows):
        raise ValueError("invalid examples")
    with output.open("xb") as f:
        np.savez(f, rows=np.array(rows, np.float32), groups=n)
    print("layouts", n, "observations", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--contacts", action="store_true")
    build(**vars(p.parse_args()))
