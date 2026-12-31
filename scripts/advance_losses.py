"""Look for missed one-ply escapes in losses, using only public rank constraints."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import intercept
from junqi.search.blockade import analyze
from scripts import advance_eval as web
from scripts.intercept_study import square


def inspect(own, first, line):
    if len(line) < 2 or line[-1][0] != 1 or line[-2][0] != 0:
        raise ValueError("expected a losing reply")
    v = web.stats.report.observe(own, first, line[:-2])
    chosen = tuple(line[-2][1:3])
    outcomes = {m: analyze(v, m) for m in v.actions}
    old = outcomes[chosen]
    if not old.can_lose:
        raise ValueError("winning reply absent from the information set")
    safe = [m for m, out in outcomes.items() if not out.can_lose]
    if safe:
        kind = "safe_alternative"
    elif all(out.always_exposed for out in outcomes.values()):
        kind = "all_exposed"
    elif old.always_exposed:
        kind = "less_exposed_alternative"
    else:
        kind = "conditional"
    return kind, chosen, old, safe


def retreats(own, first, line):
    """Last five decisions, newest first. A failed proof is inconclusive."""
    rows = []
    for t in range(len(line) - 2, max(-1, len(line) - 11), -2):
        v = web.stats.report.observe(own, first, line[:t])
        move = tuple(line[t][1:3])
        if line[t][0] or move not in v.actions:
            raise ValueError("not a decision by the losing side")
        d = intercept.Defence(v)
        safe = [intercept.holds(d, v.actions, depth) for depth in (1, 2, 3)]
        sources = len({i for i, _ in v.actions})
        horizon = max(
            (k for k, options in enumerate(safe, 1) if move in options), default=0
        )
        rows.append(
            (
                t + 1,
                sources,
                len(v.actions),
                horizon,
                *(len(options) for options in safe),
            )
        )
    return rows


class Replay:
    """Post-hoc diagnosis only. The ply is selected by looking at a loss."""

    def __init__(self, ply):
        self.ply = ply
        self.actor = web.player.actor
        self.change = None

    def step(self, own, seat, first, events, pending=None):
        a, post = web.player.step(own, seat, first, events, pending)
        if len(events) != self.ply:
            return a, post
        if (pending and (pending.promise or pending.base)) or post.promise or post.base:
            return a, post
        v = reconstruct(own, seat, first, events)
        old = rotate(a, seat)
        if not analyze(v, old).can_lose:
            raise ValueError("unexpected original")
        priors = dict(zip(v.actions, neural_prior(self.actor, v), strict=True))
        safe = [m for m in v.actions if not analyze(v, m).can_lose]
        best = max(safe, key=priors.get)
        self.change = best
        return rotate(best, seat), post


def retry(r, h, safe):
    t = len(h) - 2
    both = []
    for seat in (0, 1):
        player = Replay(t)
        line, score = web.ev.arena.play(player, r["board"], r["first"], seat)
        if line[:t] != h[:t] or score != web.ev.arena.result(
            r["board"], r["first"], line
        ):
            raise ValueError("replay drift")
        if player.change is None:
            if line != h:
                raise ValueError("unexplained change")
        elif (
            player.change not in safe
            or tuple(line[t][1:3]) != player.change
            or (score == 0 and len(line) <= len(h))
        ):
            raise ValueError("invalid alternative")
        both.append((line, score, player.change))
    if both[0] != both[1]:
        raise ValueError("different replay after rotation")
    if player.change is None:
        return "committed", []
    key = {0: "loss", 0.5: "draw", 1: "win"}[score]
    return "retry_" + key, [square(player.change[1]), len(line)]


@torch.no_grad()
def audit(job):
    group, i, r, row = job
    h, score = r["events"], r["score"]
    if row is not None:
        if "early" not in row:
            raise ValueError("missing early policy")
        item = web.stats.earlier(r, row, "early")
        h = web.stats.report.line(r, item)
        score = item["score"] if item else score
    elif web.ev.scan(web.player.actor, r) is not None:
        h, score = web.ev.arena.play(web.player, r["board"], r["first"], 0)
        if web.ev.arena.result(r["board"], r["first"], h) != score:
            raise ValueError("invalid terminal score")
    if score:
        return Counter(win=1) if score == 1 else Counter(draw=1)
    own = private_setup(r["board"], 0)
    kind, chosen, old, safe = inspect(own, r["first"], h)
    counts = Counter(loss=1, **{kind: 1})
    if safe:
        windows = retreats(own, r["first"], h)
        counts["one_source"] = int(windows[0][1] == 1)
        counts["two_at_end"] = int(bool(windows[0][-2]))
        counts["three_at_end"] = int(bool(windows[0][-1]))
        counts["earlier_three"] = int(
            any(row[3] < 3 and row[-1] for row in windows[1:])
        )
        print(group, i, "retreats", windows, flush=True)
        result, detail = retry(r, h, safe)
        print(
            group,
            i,
            len(h) - 1,
            tuple(map(square, chosen)),
            old,
            len(safe),
            result,
            detail,
            flush=True,
        )
        counts[result] += 1
    return counts


def jobs(archive, runs):
    for g, source, rows in archive:
        for r, row in web.stats.records([(g, source)], Path(rows)):
            yield g, row["game"], r, row
    if runs:
        for g, i, version, r in web.ev.jobs(runs):
            if version != "119":
                raise ValueError("expected 119")
            yield g, i, r, None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--archive", action="append", nargs=3, default=[])
    mode.add_argument("--run", action="append", nargs=2, default=[])
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=web.setup) as pool:
        total = Counter()
        for counts in pool.map(audit, jobs(args.archive, args.run)):
            total.update(counts)
        print(dict(total))
