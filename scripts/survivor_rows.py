"""Use synthetic game labels strictly after encoding the acting player's view."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.survivor import candidate, encode
from junqi.search.evidence import Evidence, combat
from scripts import siege_trial as trial
from scripts.after_rows import grouped


def rows(job):
    n, row = job
    out = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        for t, event in enumerate(r["events"]):
            p, i, j = event[:3]
            u = mem[p]
            if 2 <= u.board[i] <= 8 and u.board[j] == -13 and u.moved[j]:
                v = u.decision()
                old = rotate((i, j), p)
                if candidate(v, old):
                    x = encode(trial.actor, v, old)
                    if x:
                        k = Evidence(v.history).at[old[1]]
                        truth = abs(r["initial"][59 - k if p else k])
                        if (
                            combat(u.board[i], truth) != event[3]
                            or not 2 <= truth <= 9
                            or not x[truth - 2]
                        ):
                            raise ValueError("bad target")
                        out.append(([n, f, p, t, *old, u.board[i], truth], x))
            for z in mem:
                z.push(event)
    return out


def run(base, sources, output, workers):
    if output.exists():
        raise FileExistsError(output)
    data = []
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(base,)
    ) as pool:
        for n, batch in enumerate(pool.map(rows, grouped(sources), chunksize=8), 1):
            data.extend(batch)
            if n % 256 == 0:
                print(n, len(data), flush=True)
    keys, x = zip(*data, strict=True)
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            key=np.array(keys, dtype=np.int32),
            x=np.array(x, dtype=np.float32),
            groups=n,
        )
    print("layouts", n, "contacts", len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
