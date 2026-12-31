"""Audit all three outcomes and measure two decisions on fresh paired games."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import replay
from junqi.models import regroup_value as value
from junqi.models import replan_value as model
from scripts import continuation_eval as ev
from scripts import fit_continuation as fit
from scripts import replan_games as games
from scripts import replan_search as search
from scripts import reserve_arena as arena


def policies(weights=model.MODEL):
    root, reply = model.load(weights)
    old = value.Value(json.loads(value.MODEL.read_text()))
    return {
        "124": (False, False),
        "126": (old, False),
        "always": (old, True),
        "reply": (old, reply),
        "first": (root, False),
        "both": (root, reply),
    }


def pick(root, reply, selectors):
    """No trajectory, setup, or reward is available to either selector."""
    first, second = selectors
    if root is None or not search.use(root, first):
        return 0
    if reply is not None and search.use(reply, second):
        return 2
    return 1


def compact(root, reply, scores, policies):
    return {
        "scores": scores,
        "offers": [bool(root), bool(reply)],
        "paths": {name: pick(root, reply, policy) for name, policy in policies.items()},
    }


def summary(scores, base, width):
    a = np.asarray(scores)
    diff = a - np.asarray(base)
    group = diff.reshape(-1, width).mean(1)
    if len(group) < 2:
        raise ValueError("need multiple groups")
    rng = np.random.default_rng(12711)
    samples = np.concatenate(
        [rng.choice(group, (100, len(group))).mean(1) for _ in range(100)]
    )
    return {
        "diff": float(diff.sum()),
        "gains": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "pp": float((100 * diff.mean()).round(4)),
        "ci": (100 * np.quantile(samples, [0.025, 0.975])).round(4).tolist(),
    }


def report(rows, width):
    print("games", len(rows), "offers", np.sum([r["offers"] for r in rows], 0))
    scores = {}
    for name in rows[0]["paths"]:
        path = [r["paths"][name] for r in rows]
        a = np.array([r["scores"][i] for r, i in zip(rows, path, strict=True)])
        scores[name] = a
        print(
            name,
            len(path) - path.count(0),
            path.count(2),
            [int((a == v).sum()) for v in (1, 0.5, 0)],
            a.sum(),
            summary(a, scores["124"], width),
        )
    for x, y in (("reply", "126"), ("always", "126"), ("both", "first")):
        print(x, y, summary(scores[x], scores[y], width), flush=True)


def setup():
    global players
    arena.setup()
    players = policies()


def batch(group):
    result = []
    runs = [games.play(group, seat) for seat in (0, 1)]
    for k, ((a, d, e), (b, x, y)) in enumerate(zip(*runs, strict=True)):
        if (d, e) != (x, y):
            raise ValueError("rotated decision mismatch")
        for u, v in zip(a, b, strict=True):
            arena.verify(u, v)
            replay(u)
        n, families, _ = group[k // 2]
        if a[0]["first"] != k % 2:
            raise ValueError("incorrect initiative")
        row = compact(d, e, [arena.points(r) for r in a], players)
        row.update(n=n, first=k % 2, families=families)
        result.append(row)
    return result


def fast(path, workers):
    rows = []
    with path.open("x") as f, ProcessPoolExecutor(workers, initializer=setup) as pool:
        for block in pool.map(batch, arena.blocks("test", 4096, 12713)):
            rows.extend(block)
            for r in block:
                print(json.dumps(r, separators=(",", ":")), file=f)
            f.flush()
            if len(rows) % 512 == 0:
                print(len(rows), flush=True)
    report(rows, 2)


def validate(row, extra, actor):
    root, option = search.scan(actor, row, extra.get("backup", False))
    if (
        json.loads(json.dumps(root)) != extra["root"]
        or bool(option) != extra["possible"]
    ):
        raise ValueError("proposal mismatch")
    reply = extra["reply"]
    if reply is not None:
        if reply != json.loads(json.dumps(option)):
            raise ValueError("second features changed")
        a = row["line"]
        fit.reward(
            row["board"],
            row["first"],
            a[: reply["t"]],
            reply["moves"],
            [(a, row["after"]), (extra["events"], extra["points"])],
        )
    elif extra["points"] != row["after"] or "events" in extra:
        raise ValueError("unexpected third path")
    return root, reply


def load(source, changes, old):
    with source.open() as a, changes.open() as b:
        rows = list(map(json.loads, a))
        extras = list(map(json.loads, b))
    if len({s.get("backup", False) for s in extras}) != 1:
        raise ValueError("inconsistent candidate generation")
    if len(rows) != len(extras) or [x["i"] for x in extras] != list(
        range(1, len(rows) + 1)
    ):
        raise ValueError("incomplete pairs")
    seed, n = (ev.SEED, ev.COUNT) if old else (4501127, 32)
    ev.validate(rows, ev.fresh.schedule(ev.POOLS, seed, n))
    return list(zip(rows, extras, strict=True))


def trajectory(r, s, path):
    if path == 0:
        return r["events"], r["score"]
    if path == 1:
        return r["line"], r["after"]
    return s["events"], s["points"]


def direct(base, row, extra, selectors, path):
    line, score, trace = search.rotated(
        base, row, selectors, extra.get("backup", False)
    )
    expected = [extra["root"]] if extra["root"] else []
    if path and extra["reply"]:
        expected.append(extra["reply"])
    if (line, score) != trajectory(row, extra, path) or json.loads(
        json.dumps(trace)
    ) != expected:
        raise ValueError("live routing or trace differs")


@torch.no_grad()
def searched(source, changes, old, verify):
    search.search.setup()
    base = search.search.reserve.player
    players = policies()
    results = []
    games = load(source, changes, old)
    for i, (r, s) in enumerate(games, 1):
        d, e = validate(r, s, base.actor)
        row = compact(d, e, [r["score"], r["after"], s["points"]], players)
        results.append(row)
        if s["possible"] or row["paths"]["both"] != row["paths"]["126"]:
            print(
                i,
                row["scores"],
                row["paths"],
                e and round(players["reply"][1].gain(e["x"]), 5),
            )
        if s["possible"] and e is None:
            direct(base, r, s, (True, True), 1)
    report(results, 4)
    for i in verify:
        if not 1 <= i <= len(games):
            raise ValueError("invalid game number")
        for name in ("reply", "both"):
            direct(base, *games[i - 1], players[name], results[i - 1]["paths"][name])
            print("verified", i, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("fast")
    a.add_argument("path", type=Path)
    a.add_argument("--workers", type=int, default=3)
    b = sub.add_parser("searched")
    b.add_argument("source", type=Path)
    b.add_argument("changes", type=Path)
    b.add_argument("--old", action="store_true")
    b.add_argument("--verify", type=int, nargs="*", default=[])
    args = vars(parser.parse_args())
    (fast if args.pop("mode") == "fast" else searched)(**args)
