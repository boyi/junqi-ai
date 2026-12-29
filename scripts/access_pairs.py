"""Paired terminal returns for a stratified sample of development choices."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
from zlib import crc32

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.search.access import offers
from junqi.search.access_choice import replayed, select
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.access_rows import proposals
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.search_labels import replay_line


def options(game, rows):
    for t, group in groupby(rows, key=lambda x: x["t"]):
        pool = [x for x in group if x["alt"]]
        if not pool:
            continue
        moves = {x["j"]: tuple(x["alt"]) for x in pool}
        prior = {tuple(x["alt"]): x["prior"] for x in pool}
        j = select(moves, prior)
        v = decision(game, t)
        if replayed(v, moves[j]):
            continue
        yield next(x for x in pool if x["j"] == j)


def cases(source, features):
    for i, (r, z) in enumerate(zip(inputs(source), records(features), strict=True)):
        if r["key"] != z["key"]:
            raise ValueError("features mismatch")
        for f, (game, rows) in enumerate(zip(r["pair"], z["pair"], strict=True)):
            visited = set()
            for x in options(game, rows):
                key = (i, f, x["t"])
                if x["p"] in visited:
                    continue
                if x["kind"] != "direct" and crc32(str(key).encode()) % 7:
                    continue
                visited.add(x["p"])
                yield key, game, x


def context(actor, job):
    key, r, x = job
    t = key[-1]
    p = x["p"]
    v = decision(r, t)
    old = choose(actor, v)
    if (
        p != r["events"][t][0]
        or old != rotate(r["events"][t][1:3], p)
        or old != tuple(x["old"])
    ):
        raise ValueError("wrong reference")
    *_, safe = offers(v, old)
    prior = neural_prior(actor, v)
    paths = proposals(v, safe, prior)
    j = select(paths, dict(zip(v.actions, prior, strict=True)))
    if j != x["j"] or paths[j] != tuple(x["alt"]) or replayed(v, paths[j]):
        raise ValueError("protected choice mismatch")
    b = r["initial"] if not p else [-z for z in reversed(r["initial"])]
    if (b[j] == -11) != x["mine"]:
        raise ValueError("target mismatch")
    return v, b, paths[j], score(r, p)


def setup(base):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(base)


def run(job):
    v, b, m, baseline = context(actor, job)
    line = finish(b, v, m, actor, actor)
    replay_line(b, v, m, line)
    return {"key": job[0], "line": line, "base": baseline}


def verify(base, jobs, output):
    setup(base)
    delta = 0
    for job, y in zip(jobs, records(output), strict=True):
        v, b, m, baseline = context(actor, job)
        if job[0] != tuple(y["key"]) or baseline != y["base"]:
            raise ValueError("misaligned return")
        replay_line(b, v, m, y["line"])
        delta += y["line"]["score"] - baseline
    print("verified", len(jobs), delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("base", "source", "features", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    jobs = list(cases(args.source, args.features))
    print("pairs", len(jobs), flush=True)
    if args.verify:
        verify(args.base, jobs, args.output)
    else:
        args.output.touch(exist_ok=False)
        with ProcessPoolExecutor(
            args.workers, initializer=setup, initargs=(args.base,)
        ) as pool:
            for n, y in enumerate(pool.map(run, jobs), 1):
                append(args.output, [y])
                if n % 8 == 0 or n == len(jobs):
                    print(n, flush=True)
