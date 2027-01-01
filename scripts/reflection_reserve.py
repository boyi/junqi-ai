"""Run the exploratory bomb reserve check on full, unselected groups."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import bomb_budget as policy
from scripts import cost_trial, press_games, reflection_bombs
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.replan_eval import summary


def second(own, f, h):
    mem = Memory(own, 0, f)
    # A flag capture cannot be diverted, even if the flag is still hidden.
    used = False
    for k, e in enumerate(h[: policy.LIMIT]):
        s, i, _, c, *_ = e
        if not s and mem.board[i] == 10 and c == 3:
            if used:
                return k
            used = True
        mem.push(e)
    return None


def audit(player, own, f, h):
    pending = None
    changes = []
    for k, e in enumerate(h[: policy.LIMIT]):
        if e[0]:
            continue
        prefix = h[:k]
        m, post = player.step(own, 0, f, prefix, pending)
        if tuple(e[1:3]) != m:
            raise ValueError("unexpected continuation")
        old, state = player.base.step(own, 0, f, prefix, pending)
        if post != state:
            raise ValueError("lost original plan")
        if m != old:
            v = reconstruct(own, 0, f, prefix)
            inputs = list(match.test_views(v, f, prefix))
            if len(inputs) != 2:
                raise ValueError("missing seat")
            match.verify_choice(player, inputs, pending, (m, post))
            changes.append((k, old, m))
        pending = post
    return changes


@torch.no_grad()
def run(g):
    b, f, h = g["board"], g["first"], g["events"]
    key = [g[k] for k in cost_trial.KEYS]
    out = {"key": key, "base": g["score"], "score": g["score"]}
    own = private_setup(b, 0)
    k = second(own, f, h)
    if k is None:
        return out
    out["second"] = k
    base = games.ev.web.player
    original = tuple(h[k][1:3])
    # Ignoring plans here is a superset of all possible first changes.
    if not policy.alternative(base, own, 0, f, h[:k], original):
        return out
    player = policy.Player(base)
    line, y, *_ = games.verified(b, f, lambda: (player, base))
    changes = audit(player, own, f, line)
    if not changes:
        if line != h or y != g["score"]:
            raise ValueError("unreported change")
        return out
    if line[:k] != h[:k] or changes[0][:2] != (k, original):
        raise ValueError("different fork")

    def scan(events):
        return reflection_bombs.scan(base.actor.search, b, f, events)

    return dict(out, changes=changes, old=scan(h), new=scan(line), score=y)


def report(rows):
    active = [r for r in rows if "changes" in r]
    print(
        "all",
        len(rows),
        "second",
        sum("second" in r for r in rows),
        "changed",
        len(active),
        "moves",
        sum(len(r["changes"]) for r in active),
    )
    print("delta", summary([r["score"] for r in rows], [r["base"] for r in rows], 8))
    for mode in ("old", "new"):
        items = [r[mode] for r in active]
        print(
            mode,
            "both low",
            sum(len(x) == 2 and all(a["actual"] <= 6 for a in x) for x in items),
            "second low by 16",
            sum(
                len(x) == 2 and x[1]["ply"] <= 16 and x[1]["actual"] <= 6 for x in items
            ),
            "second low overall",
            sum(len(x) == 2 and x[1]["actual"] <= 6 for x in items),
        )
    for r in active:
        print(r["key"], r["base"], r["score"], r["changes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("group", choices=("archive", "fresh"))
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    if a.group == "archive":
        if len(a.paths) != 6:
            raise ValueError("expected 167 through 171")
        jobs = (
            g
            for name, paths in zip(
                ("fit", "check", "test"),
                (a.paths[:4], a.paths[4:5], a.paths[5:]),
                strict=True,
            )
            for g in press_games.controls(paths, name)
        )
    else:
        if len(a.paths) != 1:
            raise ValueError("expected 172")
        from scripts.reflection_report import source

        jobs = source(a.paths[0])
    games.write(a.output, a.workers, run, jobs)
    with a.output.open() as data:
        report(list(map(json.loads, data)))
