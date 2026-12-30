"""Synthetic 061 games. Label the target only after building its masked input."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.contact_risk import eligible, features
from junqi.search.evidence import Evidence
from scripts import siege_trial as trial
from scripts.after_rows import grouped


def samples(item):
    n, row = item
    result = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in (0, 1)]
        for t, event in enumerate(r["events"]):
            p, i, j = event[:3]
            # Skip quiet proposals using the pre-move memory only.
            current = mem[p]
            if (
                current.board[j] == -13
                and current.moved[j]
                and 5 <= current.board[i] <= 9
            ):
                v = current.decision()
                m = rotate((i, j), p)
                if not eligible(v, m):
                    raise ValueError("incorrect orientation")
                x = features(trial.actor, v, m)
                if x:
                    static, path = x
                    origin = Evidence(v.history).at[m[1]]
                    truth = abs(r["initial"][59 - origin if p else origin])
                    if truth == 10 and event[3] != 3:
                        raise ValueError("invalid bomb contact")
                    result.append(
                        (
                            [
                                n,
                                f,
                                p,
                                t,
                                *m,
                                v.board[m[0]],
                                int(v.history[-1][2] == m[1]),
                                truth,
                            ],
                            static,
                            path,
                        )
                    )
            for u in mem:
                u.push(event)
    return result


def run(base, sources, out, workers):
    if out.exists():
        raise FileExistsError(out)
    data = []
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(base,)
    ) as pool:
        for n, rows in enumerate(pool.map(samples, grouped(sources), chunksize=8), 1):
            data.extend(rows)
            if n % 256 == 0:
                print(n, len(data), flush=True)
    keys, features_array, paths = zip(*data, strict=True)
    with out.open("xb") as f:
        np.savez_compressed(
            f,
            keys=np.asarray(keys, dtype=np.int32),
            x=np.asarray(features_array, dtype=np.float32),
            path=np.asarray(paths, dtype=np.float32),
            groups=n,
        )
    print("layouts", n, "examples", len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
