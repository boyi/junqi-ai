"""Cold-start, fixed-board comparison with the same 053 posterior for both sides."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.safe_pairs import batch, init

GROUPS = ("six", "web", "scatter", "free")


def jobs(out, seed, blocks):
    for i in range(blocks):
        for k, group in enumerate(GROUPS):
            yield (
                i,
                out / group,
                seed + k * 1000,
                False,
                group == "web",
                group == "scatter",
            )


def play(job):
    batch(job, free=job[1].name == "free")
    return str(job[1] / f"{job[0]:03}.jsonl")


def run(candidate, baseline, out, seed, blocks, workers):
    if not 0 < blocks <= 1000 or workers < 1:
        raise ValueError("invalid block or worker count")
    out.mkdir(parents=True, exist_ok=False)
    for name in GROUPS:
        (out / name).mkdir()
    with ProcessPoolExecutor(
        workers, initializer=init, initargs=(candidate, baseline)
    ) as pool:
        for path in pool.map(play, jobs(out, seed, blocks)):
            print(path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("candidate", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=731601)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--workers", type=int, default=8)
    run(**vars(p.parse_args()))
