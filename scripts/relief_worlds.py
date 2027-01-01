"""Paired sensitivity analysis under unseen enemy deployments at public forks."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import reconstruct
from junqi.search import relief
from junqi.search.rival_draws import draws
from scripts import rival_eval as trial
from scripts.branch_audit import unchanged
from scripts.branch_rail import after

ev = trial.ev
EXAMPLES = {"145": (38, 34), "142": (47, 46)}
FRESH = {"80": (49, 44), "115": (45, 15)}


def jobs(source, count, examples=EXAMPLES):
    cases = json.loads(source.read_text())
    actor = ev.web.player.actor
    for name, old in examples.items():
        r = cases[name]
        h, f = r["events"], r["first"]
        own = [0] * 30 + r["own"]
        v = reconstruct(own, 0, f, h)
        q = relief.offer(actor, trial.model, v, old)
        if not q:
            raise ValueError("missing anchor")
        seen = set()
        for n, b in enumerate(draws(actor.search, v, count)):
            if tuple(b) in seen:
                raise ValueError("duplicate deployment")
            seen.add(tuple(b))
            for args in unchanged(v, b, f, h):
                if relief.offer(actor, trial.model, reconstruct(*args), old) != q:
                    raise ValueError("different rescue")
            for m in (old, q.move):
                yield name, n, b, f, h, m


def play(job):
    name, n, b, f, h, m = job
    p = after(b, f, h, m)
    args = ev.web.player, b, f
    line, y = ev.arena.play(*args, 0, prefix=p)
    if (
        line[: len(p)] != p
        or ev.arena.play(*args, 1, prefix=p) != (line, y)
        or ev.arena.result(b, f, line) != y
    ):
        raise ValueError("different seats")
    return {"case": name, "draw": n, "moves": line, "score": y}


def run(folder, source, output, count, workers, fresh=False):
    trial.setup(folder)
    examples = FRESH if fresh else EXAMPLES
    summary = {k: Counter() for k in examples}
    with (
        output.open("x") as f,
        ProcessPoolExecutor(
            workers, initializer=trial.setup, initargs=(folder,)
        ) as pool,
    ):
        results = pool.map(play, jobs(source, count, examples))
        for a, b in zip(results, results, strict=True):
            if (a["case"], a["draw"]) != (b["case"], b["draw"]):
                raise ValueError("incomplete pair")
            print(json.dumps([a, b], separators=(",", ":")), file=f, flush=True)
            summary[a["case"]][a["score"], b["score"]] += 1
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "source", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--count", type=int, default=12)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--fresh", action="store_true", help="Use the two 148 examples")
    run(**vars(p.parse_args()))
