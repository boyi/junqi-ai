"""Build public decision features separately from referee-only targets."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.models import relief as model
from junqi.search import relief
from scripts import relief_pairs as fast
from scripts import rival_eval as trial
from scripts.rival_follow import captures
from scripts.rival_preserve import independent

ev = trial.ev


def games(source, split, parts):
    if split:
        for i, r in fast.games(source, split):
            yield split, i, r["initial"], r["first"], r["events"]
    else:
        for _, r in trial.data.records(source, parts):
            yield r["group"], r["game"], r["board"], r["first"], r["events"]


def inputs(source, report, split, parts):
    with report.open() as f:
        for game, row in zip(
            games(source, split, parts), map(json.loads, f), strict=True
        ):
            g, i, b, first, h = game
            if (row.get("group", split), row["game"]) != (g, i) or ev.arena.result(
                b, first, h
            ) != row["base"]:
                raise ValueError("misaligned control")
            yield game, row


def build(item):
    (g, i, b, f, h), r = item
    out = {"group": g, "game": i, "base": r["base"]}
    if "at" not in r:
        return out
    t = r["at"]
    old = tuple(h[t][1:3])
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h[:t])
    rotated = reconstruct(own[::-1], 1, 1 - f, [reverse(e) for e in h[:t]])
    if v != rotated:
        raise ValueError("inconsistent seat")
    actor = ev.web.player.actor
    q = relief.offer(actor, trial.model, v, old)
    if (
        not q
        or json.loads(json.dumps(asdict(q))) != r["offer"]
        or not independent(v, q.move) <= independent(v, old)
    ):
        raise ValueError("invalid rescue")
    x, book = model.encode(actor, trial.model, rotated, old, q)
    ref = {k: flag for (k, j, _), flag in captures(v, old).items() if j == q.target}
    if ref != book:
        raise ValueError("counterstrike mismatch")
    # Labels begin here. The only next event used for classification is
    # the reply to the original move, with no hidden piece identities.
    suffix = r["suffix"]
    if (
        tuple(suffix[0][1:3]) != q.move
        or ev.arena.result(b, f, h[:t] + suffix) != r["score"]
    ):
        raise ValueError("wrong alternate game")
    label = model.event(book, q.target, h[t + 1] if t + 1 < len(h) else None)
    if x[-4 + label] <= 0:
        raise ValueError("impossible event")
    out.update(at=t, x=x, event=label, score=r["score"])
    return out


def run(folder, source, report, output, split, parts, workers):
    count = 0
    with (
        output.open("x") as f,
        ProcessPoolExecutor(
            workers, initializer=trial.setup, initargs=(folder,)
        ) as pool,
    ):
        for n, r in enumerate(
            pool.map(build, inputs(source, report, split, parts), chunksize=32), 1
        ):
            print(json.dumps(r, separators=(",", ":")), file=f)
            count += int("x" in r)
            if n % 2048 == 0:
                print(n, count, flush=True)
    print(n, count)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "source", "report", "output"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--split", choices=tuple(fast.POOLS))
    mode.add_argument("--parts", nargs="+", choices=tuple(trial.data.SPLITS))
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
