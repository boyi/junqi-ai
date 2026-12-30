"""Offline checks of eligible single-move replacements, before fitting a scorer."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.search.conversion import candidates
from junqi.search.protected import capture_safe
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.convert_trial import contexts
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.search_labels import replay_line


def first(job):
    n, row = job
    forks = []
    for f, r in enumerate(row["pair"]):
        seen = set()
        for p, v, old in contexts(r, limit=10):
            if p in seen:
                continue
            result = candidates(v, old, screen=capture_safe, extended=True)
            if not result:
                continue
            seen.add(p)
            m = min(result[1])
            forks.append(
                {"n": n, "f": f, "side": p, "t": len(v.history), "old": old, "new": m}
            )
    return forks


def setup(base):
    import torch

    from junqi.models.policy import load_actor

    global actor
    torch.set_num_threads(1)
    actor = load_actor(base)


def play(job):
    fork, r = job
    p, t = fork["side"], fork["t"]
    v = decision(r, t)
    old = choose(actor, v)
    opts = candidates(v, old, screen=capture_safe, extended=True)
    m = tuple(fork["new"])
    if (
        r["events"][t][0] != p
        or old != tuple(fork["old"])
        or not opts
        or m != min(opts[1])
    ):
        raise ValueError("wrong private proposal")
    b = r["initial"]
    if p:
        b = [-x for x in b[::-1]]
    line = finish(b, v, m, actor, actor)
    replay_line(b, v, m, line)
    return {**fork, "base": score(r, p), "line": line}


def run(sources, output, workers, base, forks):
    if bool(base) != bool(forks):
        raise ValueError("provide both checkpoint and selected forks")
    output.touch(exist_ok=False)
    if forks:
        rows = dict(grouped(sources))
        jobs = ((x, rows[x["n"]]["pair"][x["f"]]) for x in records(forks))
        with ProcessPoolExecutor(workers, initializer=setup, initargs=(base,)) as pool:
            for row in pool.map(play, jobs):
                append(output, [row])
    else:
        with ProcessPoolExecutor(workers) as pool:
            for batch in pool.map(first, grouped(sources), chunksize=8):
                if batch:
                    append(output, batch)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("sources", nargs="+", type=Path)
    p.add_argument("--base", type=Path)
    p.add_argument("--forks", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
