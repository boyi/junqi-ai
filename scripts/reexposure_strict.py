"""Prospective check of the stricter all-game intervention against 140."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search import advance140, proven_rescue, pursuit_trap
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.reexposure_audit import audit
from scripts.reexposure_proof import rows
from scripts.replan_eval import summary


class Trace(proven_rescue.Player):
    def __init__(self, base, policy):
        super().__init__(base)
        self.decision = policy(base).change
        self.changes = []

    def change(self, v, m):
        new = self.decision(v, m)
        if new:
            self.changes.append((len(v.history), m, new))
        return new


def possible(change, own, f, h):
    mem = Memory(own, 0, f)
    for e in h:
        if not e[0] and not mem.board[e[2]]:
            v = mem.decision()
            if change(v, tuple(e[1:3])):
                return True
        mem.push(e)
    return False


@torch.no_grad()
def run(job, *, policy=proven_rescue.Player, scan=possible):
    g, _ = job
    info = {k: g[k] for k in ("group", "game", "side", "first")}
    base = games.ev.web.player
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    agent = policy(base)
    if not scan(agent.change, own, f, h):
        return info
    line, y, a, c = games.verified(b, f, lambda: (Trace(base, policy), base))
    edits = a[0].changes
    if edits != c[0].changes:
        raise ValueError("changes depend on seat")
    if not edits:
        if h != line:
            raise ValueError("unreported change")
        return dict(info, blocked=True)
    t = edits[0][0]
    if h[:t] != line[:t] or tuple(h[t][1:3]) != edits[0][1]:
        raise ValueError("unexpected divergence")
    for i, old, new in edits:
        prefix = line[:i]
        v = reconstruct(own, 0, f, prefix)
        if tuple(line[i][1:3]) != new or agent.change(v, old) != new:
            raise ValueError("incorrect intervention")
        match.verify_choice(
            agent,
            match.test_views(v, f, prefix),
            None,
            (new, advance140.State()),
        )
    return dict(info, edits=edits, suffix=line[t:], score=y)


def metrics(g, h, t):
    b, f = g["board"], g["first"]
    count = Counter()
    for name, _, _, taken in rows(b, f, h):
        if name in ("ours", "true", "attack", "theirs", "both"):
            count[name] += 1
            count[f"{name}_taken"] += taken
    for i, _, options, hit in audit(b, f, h):
        if i == t:
            count["risk"] += bool(options)
            count["hit"] += hit
        if i >= t:
            count["quiet"] += 1
            count["exposure"] += bool(options)
            count["taken"] += hit
            count["within_6"] += hit and i < t + 6
    return count


def report(path, source):
    before, after = Counter(), Counter()
    a, b = [], []
    changed = steps = blocked = 0
    initiative = [0.0, 0.0]
    with path.open() as src:
        for (g, _), r in zip(match.source([source]), map(json.loads, src), strict=True):
            if any(r[k] != g[k] for k in ("group", "game", "side", "first")):
                raise ValueError("wrong match")
            edits = r.get("edits", [])
            expected = {"group", "game", "side", "first"}
            if edits:
                expected.update(("edits", "suffix", "score"))
            elif r.get("blocked") is True:
                expected.add("blocked")
            if expected != r.keys():
                raise ValueError("invalid treatment")
            h = g["events"]
            a.append(g["score"])
            blocked += int(bool(r.get("blocked")))
            if not edits:
                b.append(a[-1])
                continue
            changed += 1
            steps += len(edits)
            times = [step[0] for step in edits]
            t = times[0]
            if times != sorted(set(times)) or not 1 <= t < len(h):
                raise ValueError("invalid edit order")
            line = h[:t] + r["suffix"]
            if h[t][1:3] != edits[0][1] or h[t] == line[t]:
                raise ValueError("bad reference")
            if games.ev.arena.result(g["board"], g["first"], line) != r["score"]:
                raise ValueError("bad score")
            if any(
                i >= len(line)
                or line[i][0]
                or line[i][3]
                or line[i][1:3] != new
                or old == new
                for i, old, new in edits
            ):
                raise ValueError("bad action")
            b.append(r["score"])
            initiative[g["first"]] += b[-1] - a[-1]
            before.update(metrics(g, h, t))
            after.update(metrics(g, line, t))
    print("changed", changed, "edits", steps, "blocked", blocked)
    print("scores", [b.count(x) for x in (1, 0.5, 0)], summary(b, a, 8))
    diff = [y - x for x, y in zip(a, b, strict=True)]
    blocks = [sum(diff[i : i + 8]) for i in range(0, len(diff), 8)]
    print(
        "first/second",
        initiative,
        "blocks +/-",
        sum(x > 0 for x in blocks),
        sum(x < 0 for x in blocks),
    )
    print("in changed games", dict(before), dict(after))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--workers", type=int, default=4)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--buffer", action="store_true")
    modes.add_argument("--prevent", action="store_true")
    modes.add_argument("--combined", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    if args.report:
        report(args.path, args.source)
    else:
        policy = pursuit_trap.Player if args.prevent else proven_rescue.Player
        if args.buffer:
            policy = pursuit_trap.Buffer
        if args.combined:
            policy = pursuit_trap.Combined
        games.write(
            args.path,
            args.workers,
            partial(run, policy=policy),
            match.source([args.source]),
        )
