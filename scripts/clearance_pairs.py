"""One-step paired returns for prospective routes, with 061 on both continuations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.agents.inference import neural_prior
from junqi.envs.game import rotate
from junqi.search.access import offers
from junqi.search.clearance_plan import delays
from junqi.search.escort import strips_cover
from junqi.search.support import comparison
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.access_pairs import options
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.route_trial import players
from scripts.search_labels import replay_line


def setup(root):
    global base, ref
    base, ref = players(root)


def cases(folder, group):
    """One example per layout, first player, side and probability band."""
    for name in group:
        games = inputs(folder / f"{name}.jsonl")
        rows = records(folder / f"{name}-rows.jsonl")
        for n, (row, features) in enumerate(zip(games, rows, strict=True)):
            if row["key"] != features["key"]:
                raise ValueError("feature archive order changed")
            for f, (game, actions) in enumerate(
                zip(row["pair"], features["pair"], strict=True)
            ):
                used = set()
                for item in options(game, actions):
                    if item["kind"] != "quiet":
                        continue
                    prob = item["x"][0]
                    key = (item["p"], prob >= 0.75)
                    if prob < 0.5 or key in used:
                        continue
                    used.add(key)
                    yield [name, n, f, item["t"]], game, item


def context(job):
    key, game, item = job
    t = key[-1]
    p = item["p"]
    v = decision(game, t)
    old = rotate(game["events"][t][1:3], p)
    if game["events"][t][0] != p or old != tuple(item["old"]) or choose(base, v) != old:
        raise ValueError("unexpected parent decision")
    prepared = offers(v, old)
    prior = neural_prior(base, v)
    s = ref.search
    j, m, _, z = comparison(s.layout_net, s.forecasts, v, old, prior, prepared)
    if (
        m != tuple(item["alt"])
        or j != item["j"]
        or v.board[m[1]]
        or z[3] != 2 * (item["x"][0] - 0.5)
    ):
        raise ValueError("unreproducible offer")
    g = prepared[1]
    blocked = delays(v.board, g.known, old, m) or strips_cover(g, old, m, j)
    return v, old, m, j, blocked


def label(job, saved=None):
    key, game, item = job
    v, _, m, j, blocked = context(job)
    p = item["p"]
    board = game["initial"] if p == 0 else [-r for r in reversed(game["initial"])]
    out = {
        "key": key,
        "side": p,
        "target": j,
        "move": list(m),
        "base": score(game, p),
        "blocked": blocked,
    }
    if saved is not None and out != {k: val for k, val in saved.items() if k != "line"}:
        raise ValueError("training example mismatch")
    if blocked:
        if saved is not None and "line" in saved:
            raise ValueError("unexpected protected move")
        return out
    line = finish(board, v, m, base, base) if saved is None else saved["line"]
    replay_line(board, v, m, line)
    return {**out, "line": line}


def single(task):
    return label(*task)


def run(root, folder, group, output, workers, verify):
    jobs = cases(folder, group)
    if verify:
        work = zip(jobs, records(output), strict=True)
    else:
        output.touch(exist_ok=False)
        work = ((job, None) for job in jobs)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        n = 0
        for n, row in enumerate(pool.map(single, work), 1):
            if not verify:
                append(output, [row])
            if n % 32 == 0:
                print(n, row["key"][0], flush=True)
        print("total", n)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("group", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
