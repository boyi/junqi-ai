"""Exploratory extension of the same exposure check to the first re-attack."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import regroup, retry_cover, tempo_cover
from scripts import cost_trial, press_games, tempo_check
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.replan_eval import summary


@torch.no_grad()
def run(job, *, risk):
    g, r, h = job
    out = {
        "key": [g[k] for k in cost_trial.KEYS],
        "base": g["score"],
        "raw": r.get("score", g["score"]),
    }
    if not h:
        return out
    v, m, a, _ = press_games.fork(g, r)
    if tempo_cover.hazards(v, a):
        return dict(out, blocked=True)
    out["guard"] = r["score"]
    if len(r["decisions"]) == 1 or not r["decisions"][1][2]:
        return out
    k, old, new = r["decisions"][1]
    old, new = tuple(old), tuple(new)
    b, f = g["board"], g["first"]
    u = reconstruct(private_setup(b, 0), 0, f, h[:k])
    watch = regroup.Watch(v, m, a)
    if watch.due(u) != old:
        raise ValueError("unrelated attack")
    threats = tempo_cover.hazards(u, new)
    out.update(k=k, second=new)
    if not threats:
        return out
    base = games.ev.web.player
    player = retry_cover.Player(base, risk)
    inputs = list(match.test_views(u, f, h[:k]))
    if len(inputs) != 2:
        raise ValueError("missing seat")
    pending = regroup.State(decided=True, watch=watch)
    done = regroup.State(decided=True)
    match.verify_choice(tempo_cover.Player(base, risk), inputs, pending, (new, done))
    match.verify_choice(player, inputs, pending, (old, done))
    line, y, *_ = games.verified(b, f, lambda: (player, base))
    if line[:k] != h[:k] or tuple(line[k][1:3]) != old:
        raise ValueError("different intervention")
    if "once" in r and y != r["once"]:
        raise ValueError("different once-only score")
    reply = h[k + 1] if len(h) > k + 1 else None
    hit = bool(
        reply and reply[1] in threats and reply[2] == new[1] and reply[3] in (1, 3)
    )
    return dict(
        out, attack=old, sources=sorted(threats), hit=hit, rank=u.board[new[0]], retry=y
    )


def report(path):
    with path.open() as f:
        rows = list(map(json.loads, f))
    changed = [r for r in rows if "retry" in r]
    print(
        "changes",
        len(changed),
        "second",
        sum("k" in r for r in rows),
        "hit",
        sum(r["hit"] for r in changed),
    )
    base = [r["base"] for r in rows]
    raw = [r["raw"] for r in rows]
    guard = [r.get("guard", r["base"]) for r in rows]
    second = [r.get("retry", y) for r, y in zip(rows, guard, strict=True)]
    for name, scores, ref in (
        ("raw", raw, base),
        ("guard", guard, base),
        ("retry", second, base),
        ("retry vs guard", second, guard),
    ):
        print(name, Counter(scores), summary(scores, ref, 8))
    for r in changed:
        print(
            r["key"],
            r["attack"],
            r["second"],
            r["sources"],
            r["hit"],
            r["guard"],
            r["retry"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=press_games.GROUPS)
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(
        a.output,
        a.workers,
        partial(run, risk=tempo_check.frozen(a.policy)),
        press_games.paired(a.paths, a.split, a.trial),
    )
    report(a.output)
