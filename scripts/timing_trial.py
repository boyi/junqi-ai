"""Pair 083 with 061, retaining the complete trace of accepted and skipped openings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.models.policy import load_actor
from junqi.search.timing import TimingSearch
from junqi.training.storage import append
from scripts.access_rows import planned
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.search_arena import identical
from scripts.search_labels import replay_line
from scripts.support_arena import candidate
from scripts.support_report import report


def checkpoint(root):
    parent = candidate(
        *(root / k for k in ("061.pt", "full077.pt", "forecast.pt", "gain.pt"))
    )
    if not identical(load(root / "082.pt"), parent):
        raise ValueError("expected 082 weights")
    data = dict(parent, reaction083=load(root / "reaction.pt"))
    TimingSearch(data)
    return data


def setup(root):
    global actors
    torch.set_num_threads(1)
    if not identical(load(root / "083.pt"), checkpoint(root)):
        raise ValueError("inconsistent reaction package")
    actors = load_actor(root / "061.pt"), load_actor(root / "083.pt")


def group(row):
    base, trial = actors
    choices = []
    changes = []
    for f, r in enumerate(row["pair"]):
        done = set()
        for t, p, v, old, prepared in planned(r):
            if p in done or not prepared[-1]:
                continue
            plan = trial.search.evaluate(v, old, neural_prior(base, v), prepared)
            if plan is None:
                continue
            m = plan.selected
            if choose(base, v) != old or choose(trial, v) != (m or old):
                raise ValueError("masked decision mismatch")
            choices.append(dict(first=f, side=p, t=t, old=old, **asdict(plan)))
            if m is None:
                continue
            done.add(p)
            board = r["initial"] if not p else [-x for x in reversed(r["initial"])]
            line = finish(board, v, m, trial, base)
            replay_line(board, v, m, line)
            changes.append(
                {
                    "first": f,
                    "side": p,
                    "t": t,
                    "target": plan.target,
                    "move": m,
                    "line": line,
                    "base": score(r, p),
                }
            )
    return {"key": row["key"], "choices": choices, "changes": changes}


def run(root, source, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for n, z in enumerate(pool.map(group, inputs(source)), 1):
            append(output, [z])
            if n % 8 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--build", action="store_true")
    modes.add_argument("--report", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.build:
        data = checkpoint(args.root)
        with (args.root / "083.pt").open("xb") as f:
            torch.save(data, f)
    elif not args.source or not args.output:
        parser.error("must specify --source and --output")
    elif args.report:
        report(args.source, args.output, "083", args.root)
    else:
        run(args.root, args.source, args.output, args.workers)
