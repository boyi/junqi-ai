"""Compare the one-ply intervention with following through on the next actual turn."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import coverage_status, moves

from junqi.envs.game import private_setup, reconstruct
from junqi.search import handoff
from junqi.search import handoff_follow as follow
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard, after
from junqi.search.rescue import Defence
from scripts import cost_trial, handoff_trial
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.replan_eval import summary


def pressure(v, old, attack):
    """Can the last mover take the follower or the officer that would have moved?"""
    g = Guard(v, Evidence(v.history))
    p = v.history[-1][2]
    i, j = attack
    if p not in g.known or p == j:
        return False, False
    # Assume the follower wins and occupies j. Check the last mover's
    # supported ranks one at a time, including engineer-only routes.
    board = after(g.possible, i, j)
    home = old[0]
    lost = [False, False]
    for rank in g.known[p]:
        board[p] = -rank
        targets = {z for x, z in moves(board, 1) if x == p}
        for k, t in enumerate((j, home)):
            if t in targets and 5 <= board[t] <= 9 and combat(rank, board[t]) in (1, 3):
                lost[k] = True
    return tuple(lost)


def jobs(paths, trials):
    with trials.open() as f:
        for g, r in zip(handoff_trial.source(paths), map(json.loads, f), strict=True):
            if (
                any(g[k] != r[k] for k in cost_trial.KEYS)
                or len(r.get("edits", [])) > 1
            ):
                raise ValueError("misaligned handoff")
            yield g, r


@torch.no_grad()
def run(job):
    g, r = job
    line, one = cost_trial.line(g, r)
    info = {k: g[k] for k in cost_trial.KEYS}
    info.update(base=g["score"], one=one, finish=one)
    if not r.get("edits"):
        return info
    t, m, a = r["edits"][0]
    if len(line) <= t + 2:
        return dict(info, kind="terminal")
    b, f = g["board"], g["first"]
    own = private_setup(b, 0)
    root = reconstruct(own, 0, f, line[:t])
    q = handoff.offer(root, tuple(m))
    if not q or q.move != tuple(a):
        raise ValueError("different plan")
    k = t + 2
    h = line[:k]
    v = reconstruct(own, 0, f, h)
    old = tuple(line[k][1:3])
    kind, move = follow.opportunity(v, q, old)
    info.update(kind=kind)
    if not move:
        return info
    base = games.ev.web.player
    ref, post = base.step(own, 0, f, h)
    if ref != old:
        raise ValueError("different 140 continuation")
    n = follow.wins(base, v, move)
    agent = follow.Finish(base)
    pending = follow.Pending(root, q)
    new, state = agent.step(own, 0, f, h, pending)
    expected = move if n >= 6 and post == handoff.State().base else old
    if new != expected or state != handoff.State(post, True):
        raise ValueError("unexpected reaction")
    match.verify_choice(
        agent, match.test_views(root, f, line[:t]), None, (q.move, pending)
    )
    match.verify_choice(agent, match.test_views(v, f, h), pending, (new, state))
    d = Defence(v)
    info.update(
        votes=n,
        original_short=bool(d.check([old], 3, True)),
        attack_short=bool(d.check([move], 3, True)),
        coverage=[
            coverage_status(v.board, d.masks, v.quiet, move, 3, fuel)
            for fuel in (16000, 1000000)
        ],
    )
    if new == old:
        return info
    # Audit this risk without changing the chosen move.
    info["pressure"] = pressure(v, old, new)
    outcome, y, *_ = games.verified(b, f, lambda: (follow.Finish(base), base))
    if outcome[:k] != h or tuple(outcome[k][1:3]) != new:
        raise ValueError("wrong second fork")
    reply = outcome[k + 1] if len(outcome) > k + 1 else None
    took = reply and reply[1] == h[-1][2] and reply[3] in (1, 3)
    info["punished"] = [
        danger and bool(took and reply[2] == square)
        for danger, square in zip(info["pressure"], (new[1], old[0]), strict=True)
    ]
    return dict(
        info, finish=y, ply=k + 1, old=old, new=new, hit=outcome[k][3], end=len(outcome)
    )


def report(path):
    with path.open() as f:
        rows = list(map(json.loads, f))
    print("roles", len(rows), Counter(r["kind"] for r in rows if "kind" in r))
    budget = Counter(
        (r["original_short"], r["attack_short"], tuple(r["coverage"]))
        for r in rows
        if "votes" in r
    )
    print("proof (original, attack, rail status low/high)", budget)
    edits = [r for r in rows if "ply" in r]
    print("changes", len(edits), Counter(r["hit"] for r in edits))
    print(
        "pressure / punished",
        Counter((tuple(r["pressure"]), tuple(r["punished"])) for r in edits),
    )
    print(
        "points under pressure",
        sum(r["finish"] - r["one"] for r in edits if any(r["pressure"])),
    )
    values = {name: [r[name] for r in rows] for name in ("base", "one", "finish")}
    print("points", {k: sum(v) for k, v in values.items()})
    for right in ("base", "one"):
        print("finish vs", right, summary(values["finish"], values[right], 8))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.output, a.workers, run, jobs(a.paths, a.trials))
    report(a.output)
