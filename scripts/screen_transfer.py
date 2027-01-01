"""Replay score-changing fast forks with search. This is a diagnostic sample."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import private_setup
from scripts import screen_eval as trial
from scripts import screen_study as study


def jobs(raw, report, seed, n):
    seen = 0
    with report.open() as inp:
        for job, row in zip(
            trial.sample(raw, (seed, n)), map(json.loads, inp), strict=True
        ):
            group, i = job[:2]
            if (group, i) != (row["group"], row["game"]):
                raise ValueError("wrong comparison")
            seen += 1
            if row.get("score", row["base"]) != row["base"]:
                yield job, row
    if seen != 2 * n:
        raise ValueError("partial sample")


def resume(item):
    (_, i, b, f, h, _), r = item
    t, q = trial.find(trial.ev.web.player.actor, private_setup(b, 0), f, h)
    if (
        t != r["at"]
        or tuple(r["suffix"][0][1:3]) != q.move
        or trial.ev.arena.result(b, f, h) != r["base"]
        or trial.ev.arena.result(b, f, h[:t] + r["suffix"]) != r["score"]
    ):
        raise ValueError("invalid fast game")
    lines = []
    for m in [tuple(h[t][1:3]), q.move]:
        prefix = study.after(b, f, h[:t], m)
        line = study.play((b, f, prefix, m, None))
        lines.append(line)
    return {"game": i, "at": t, "fast": [r["base"], r["score"]], "lines": lines}


def run(raw, report, seed, count, output, workers):
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=trial.ev.web.setup) as pool,
    ):
        for row in pool.map(resume, jobs(raw, report, seed, count)):
            print(json.dumps(row, separators=(",", ":")), file=out, flush=True)
            print(
                row["game"], row["fast"], [x["score"] for x in row["lines"]], flush=True
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("raw", "report", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
