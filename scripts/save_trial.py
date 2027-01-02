"""Screen recorded moves, then play both policies from the opening in both seats."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import pursuit_check, save_bomb
from scripts import mine_guard_rival, prevent_games, prevent_pressure, prevent_scan
from scripts import reexposure_games as games
from scripts.reexposure_match import role


def incumbent():
    return pursuit_check.Player(
        prevent_games.incumbent(), games.ev.web.player, mode="double"
    )


def controls(path, changes, previous):
    original = list(prevent_scan.source(path, previous))
    with changes.open() as src:
        rows = list(map(json.loads, src))
    # Check keys, scores, divergence and replay of each changed suffix.
    list(prevent_pressure.cases(original, rows))
    for g, row in zip(original, rows, strict=True):
        if row["mode"] != "double":
            raise ValueError("expected frozen 184")
        if "changes" in row:
            t = row["changes"][0]["ply"]
            g = dict(g, events=g["events"][:t] + row["suffix"], score=row["score"])
        yield role(g, 0)


def archive(paths):
    seen = set()
    for path in paths:
        for g in games.stream(path):
            key = g["group"], g["game"]
            if key in seen or int(key[0].rstrip("b")) > 181:
                raise ValueError("expected distinct 140 self-play controls")
            seen.add(key)
            for side in (0, 1):
                yield role(g, side)


def screen(g, *, reply_only=False):
    """Plans can veto suggestions, so screen without them."""
    mem = Memory(private_setup(g["board"], 0), 0, g["first"])
    for e in g["events"]:
        s, a, b = e[:3]
        if not s and mem.board[a] == 10 and mem.board[b] == -13:
            v = mem.decision()
            if save_bomb.propose(v, (a, b), reply_only=reply_only):
                return True
        mem.push(e)
    return False


def run(g, *, reply_only=False):
    b, f = g["board"], g["first"]
    other = mine_guard_rival.Rival() if g["group"] == "182" else games.ev.web.player
    h, y, *_ = games.verified(b, f, lambda: (incumbent(), other))
    if g["group"] in ("182", "184", "184b") and (h, y) != (g["events"], g["score"]):
        raise ValueError("changed baseline")
    line, score, *_ = games.verified(
        b, f, lambda: (save_bomb.Player(incumbent(), reply_only=reply_only), other)
    )
    row = {
        "key": [g["group"], g["game"], g["side"]],
        "base": y,
        "score": score,
        "lengths": [len(h), len(line)],
    }
    if h == line:
        return row
    k = next(i for i, (x, z) in enumerate(zip(h, line)) if x != z)
    v = reconstruct(private_setup(b, 0), 0, f, h[:k])
    old, new = tuple(h[k][1:3]), tuple(line[k][1:3])
    if (
        h[k][0]
        or new != save_bomb.propose(v, old, reply_only=reply_only)
        or line[k][3] != 1
    ):
        raise ValueError("unexpected divergence")
    return dict(row, ply=k, old=old, new=new, kind=save_bomb.kind(v, old, new))


def report(rows):
    for label in ("same", "reply", "elsewhere", None):
        pairs = Counter((r["base"], r["score"]) for r in rows if r.get("kind") == label)
        print(label, sum(pairs.values()), pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--changes", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reply-only", action="store_true")
    a = p.parse_args()
    if a.changes:
        (path,) = a.paths
        source = controls(path, a.changes, a.previous)
    elif a.previous:
        p.error("--previous requires --changes")
    else:
        source = archive(a.paths)
    jobs = []
    n = 0
    for n, g in enumerate(source, 1):
        if screen(g, reply_only=a.reply_only):
            jobs.append(g)
    print("roles", n, "selected", len(jobs), flush=True)
    games.write(a.output, a.workers, partial(run, reply_only=a.reply_only), jobs)
    with a.output.open() as src:
        report(list(map(json.loads, src)))
