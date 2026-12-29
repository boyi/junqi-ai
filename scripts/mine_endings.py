"""Pair each eligible development attack with the engineer on the same army."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.mine_risk import alternative
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.search_labels import replay_line


def cases(source, risks):
    for i, (row, pred) in enumerate(zip(inputs(source), records(risks), strict=True)):
        if row["key"] != pred["key"]:
            raise ValueError("reference and features do not match")
        for first, (r, offers) in enumerate(
            zip(row["pair"], pred["pair"], strict=True)
        ):
            for x in offers:
                if x["alt"] is not None:
                    yield (i, first, x["t"]), r, x


def context(actor, job):
    key, r, x = job
    t = key[-1]
    side = r["events"][t][0]
    v = decision(r, t)
    old = choose(actor, v)
    alt = alternative(
        actor, v, old, Guard(v, Evidence(v.history, stable_sampling=True))
    )
    if (
        side != x["side"]
        or old != rotate(r["events"][t][1:3], side)
        or old != tuple(x["old"])
        or alt != tuple(x["alt"])
    ):
        raise ValueError("unreproducible choice")
    b = r["initial"] if not side else [-z for z in reversed(r["initial"])]
    if (b[old[1]] == -11) != x["mine"]:
        raise ValueError("misaligned mine label")
    return v, b, alt, score(r, side)


def setup(base):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(base)


def run(job):
    v, b, alt, baseline = context(actor, job)
    line = finish(b, v, alt, actor, actor)
    replay_line(b, v, alt, line)
    return {"key": job[0], "base": baseline, "line": line}


def paired(actor, source, risks, output):
    for job, row in zip(cases(source, risks), records(output), strict=True):
        v, b, alt, baseline = context(actor, job)
        if job[0] != tuple(row["key"]) or row["base"] != baseline:
            raise ValueError("mismatched pair")
        replay_line(b, v, alt, row["line"])
        yield job[0], job[2], row["line"]["score"] - baseline


def main(base, source, risks, output, workers, verify):
    if verify:
        setup(base)
        rows = list(paired(actor, source, risks, output))
        print("verified", len(rows), sum(d for _, _, d in rows))
        return
    jobs = list(cases(source, risks))
    print("jobs", len(jobs), flush=True)
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(base,)) as pool:
        for n, row in enumerate(pool.map(run, jobs), 1):
            append(output, [row])
            if n % 8 == 0 or n == len(jobs):
                print(n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "source", "risks", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify", action="store_true")
    main(**vars(parser.parse_args()))
