"""Read partitioned self-play; keep only public prefixes, not enemy layouts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi._engine import forced_lines

from junqi.envs.game import Memory, bucket, private_setup, replay
from junqi.search import breakthrough as bt
from junqi.search.sampling import opening
from junqi.training.storage import append, records


def extract(job):
    r, split = job
    b = r["initial"]
    if split not in ("train", "valid") or any(
        bucket(h) not in (range(8) if split == "train" else (8,))
        for h in (b[30:], [-x for x in b[:30][::-1]])
    ):
        raise ValueError("incorrect self-play split")
    if r["players"] not in (["fast", "fast"], ["control", "control"]):
        raise ValueError("expected self-play")
    replay(r)
    mem = [Memory(private_setup(b, p), p, r["first"]) for p in (0, 1)]
    out = []
    for e in r["events"]:
        a = mem[e[0]]
        if bt.eligible(a.board):
            v = a.decision()
            info = bt.position(v)
            if (
                info
                and len(v.actions) > 1
                and not forced_lines(v.board, info[2], v.quiet, 3)[1]
            ):
                plan = bt.search(v, info, [])
                if plan:
                    out.append(
                        {
                            "own": opening(v)[30:],
                            "events": [[*e[:4], *e[5:]] for e in v.history],
                            "move": plan.move,
                            "depth": plan.remaining + 1,
                        }
                    )
        for m in mem:
            m.push(e)
    return out


def run(files, split, out, workers):
    out.touch(exist_ok=False)
    c = Counter()
    jobs = ((r, split) for f in files for r in records(f))
    with ProcessPoolExecutor(workers) as pool:
        for i, rows in enumerate(pool.map(extract, jobs, chunksize=12), 1):
            if rows:
                append(out, rows)
                for row in rows:
                    c[row["depth"]] += 1
                    c["far"] += row["move"][1] >= 15
                    c["inferred"] += all(e[-1] < 0 for e in row["events"])
            if i % 512 == 0:
                print(i, c, flush=True)
    print(split, c)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("train", "valid"))
    p.add_argument("out", type=Path)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
