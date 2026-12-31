"""Three terminal returns per opening: original, interrupt, and reconsider."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import bucket, replay
from junqi.formation_pool import SPLITS
from junqi.models.regroup import WIDTH
from junqi.models.replan import Intention, options
from scripts import reserve_arena as arena
from scripts.continuation_games import halves
from scripts.crossed_pairs import identity


def blocks(source, split):
    """An archived opportunity screens the opening only. Discard all prior scores."""
    groups = [[], []]
    seen = set()
    with source.open() as f:
        for n, row in enumerate(map(json.loads, f)):
            if n != row["n"]:
                raise ValueError("unexpected board index")
            for h in halves(row["board"]):
                key = identity(h)
                if key in seen or bucket(h) not in SPLITS[split]:
                    raise ValueError("repeated or misplaced army")
                seen.add(key)
            used = set()
            for offer in row["cases"]:
                first = offer["first"]
                if first not in (0, 1) or first in used:
                    raise ValueError("unexpected initiative")
                used.add(first)
                groups[first].append((n, row["families"], row["board"]))
                if len(groups[first]) == 32:
                    yield first, groups[first]
                    groups[first] = []
    for first, g in enumerate(groups):
        if g:
            yield first, g


def play(group, seat, first=None):
    starts = {}
    seconds = {}

    def intervene(k, v, choice, _):
        move = v.actions[choice]
        if k not in starts:
            d = options(arena.player.actor, v, move)
            if d:
                starts[k] = d
                if k % 3:
                    return v.actions.index(d["moves"][1])
        elif k % 3 and len(v.history) == starts[k]["t"] + 2:
            root = starts[k]
            plan = Intention(root["t"], *root["moves"])
            d = options(arena.player.actor, v, move, plan)
            if d:
                seconds[k] = d
                if k % 3 == 2:
                    return v.actions.index(d["moves"][1])
        return choice

    tables = arena.play(
        group, seat, ("unseen",) * 3, intervene=intervene, initiative=first
    )
    triples = []
    for k in range(0, len(tables), 3):
        a, b, c = [r for r, _ in tables[k : k + 3]]
        if not starts.get(k) == starts.get(k + 1) == starts.get(k + 2) or seconds.get(
            k + 1
        ) != seconds.get(k + 2):
            raise ValueError("unstable observations")
        d, e = starts.get(k), seconds.get(k + 1)
        for left, right, case in ((a, b, d), (b, c, e)):
            u, w = left["events"], right["events"]
            if case is None:
                if u != w:
                    raise ValueError("unexplained divergence")
            else:
                t = case["t"]
                if u[:t] != w[:t] or u[t] == w[t]:
                    raise ValueError("bad fork")
        triples.append(((a, b, c), d, e))
    return triples


def batch(job):
    first, group = job
    rows = []
    for (n, _, board), (lines, d, e) in zip(group, play(group, 0, first), strict=True):
        if not d:
            raise ValueError("screened opportunity did not recur")
        for line in lines:
            replay(line)
        rows.append(
            {
                "n": n,
                "first": first,
                "board": board,
                "root": d,
                "reply": e,
                "scores": [arena.points(r) for r in lines],
            }
        )
    return rows


def validate(source, output):
    records = {}
    with source.open() as f:
        for r in map(json.loads, f):
            for d in r["cases"]:
                records[r["n"], d["first"]] = (r["board"], d)
    with output.open() as f:
        for r in map(json.loads, f):
            b, d = records.pop((r["n"], r["first"]))
            a = r["root"]
            if (
                b != r["board"]
                or d["t"] != a["t"]
                or d["moves"] != a["moves"]
                or d["x"] != [x[:WIDTH] for x in a["x"]]
                or d["scores"] != r["scores"][:2]
            ):
                raise ValueError(
                    f"archived trajectory changed at {r['n']}, {r['first']}"
                )
    if records:
        raise ValueError("missing decisions")


def run(source, split, output, workers):
    n = m = 0
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=arena.setup) as pool,
    ):
        for rows in pool.map(batch, blocks(source, split)):
            for r in rows:
                n += 1
                m += int(r["reply"] is not None)
                print(json.dumps(r, separators=(",", ":")), file=f)
            f.flush()
            print(n, m, flush=True)
    validate(source, output)
    print("matched", n, m, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("split", choices=("train", "dev"))
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
