"""Check the web player against frozen 140 and score fresh matched boards."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from junqi import challenge119, challenge140
from scripts import exits_report as stats

trial = stats.trial
ev = trial.ev


def setup():
    global player
    ev.arena.search.setup()
    player = challenge140.load()[1].player


class Timed:
    def __init__(self, player):
        self.player = player
        self.actor = player.actor
        self.times = []

    def step(self, *args):
        start = perf_counter()
        result = self.player.step(*args)
        self.times.append((perf_counter() - start) * 1000)
        return result


@torch.no_grad()
def replay(pair):
    r, row = pair
    if "early" not in row:
        raise ValueError("expected exits_renew --early output")
    item = stats.earlier(r, row, "early")
    line = stats.report.line(r, item)
    if line == r["events"] and not (item and item["actions"]):
        return {}, []
    web = Timed(player)
    c = challenge119.verifier(web, challenge140.TAG)(
        {"initial": r["board"], "side": 1, "first": r["first"], "events": line}
    )
    c["changed"] = int(line != r["events"])
    c["early"] = int(bool(row["early"]))
    return c, web.times


@torch.no_grad()
def evaluate(job):
    g, i, version, r = job
    if version != "119":
        raise ValueError("expected 119")
    counts = Counter(games=1)
    web = Timed(player)
    h, base = r["events"], r["score"]
    y = base
    # The first intervention must be a 139 interception. Ignore pending
    # attacks in this screen so false positives only add complete reruns.
    start = ev.scan(web.actor, r)
    if start is not None:
        counts["rerun"] += 1
        line, y = ev.arena.play(web, r["board"], r["first"], 0)
        if (line, y) != ev.arena.play(web, r["board"], r["first"], 1):
            raise ValueError("different play after rotation")
        frozen = trial.Player(False, early=True)
        if (line, y) != ev.arena.play(frozen, r["board"], r["first"], 0):
            raise ValueError("web player drift")
        if ev.arena.result(r["board"], r["first"], line) != y:
            raise ValueError("wrong result")
        nodes = frozen.actions
        if nodes:
            t = nodes[0]["at"]
            if t < start or h[:t] != line[:t] or tuple(h[t][1:3]) != nodes[0]["old"]:
                raise ValueError("different first intervention")
            changed = [z for z in nodes if "replaced" in z]
            if changed and "depth" not in changed[0]:
                raise ValueError("missing prior commitment")
            counts["early"] = int(bool(changed))
            item = json.loads(json.dumps({"actions": nodes, "score": y}))
            extra, _ = stats.verify(web.actor, r, item, line, "strict", set())
            counts.update(extra)
            counts["changed"] += int(line != h)
            counts["ply"] = t + 1
            counts["terminal"] = len(line)
            counts["end_code"] = line[-1][3]
        elif (line, y) != (h, base):
            raise ValueError("unexplained drift")
    return g, i, base, y, counts, web.times


def run(workers, runs, archive):
    if bool(runs) == bool(archive):
        raise ValueError("choose either fresh or archived games")
    times = []
    totals = Counter()
    scores = []
    base = []
    with ProcessPoolExecutor(workers, initializer=setup) as pool:
        if archive:
            pairs = (
                pair
                for g, source, rows in archive
                for pair in stats.records([(g, source)], Path(rows))
            )
            for counts, ms in pool.map(replay, pairs):
                totals["games"] += 1
                totals.update(counts)
                times.extend(ms)
        else:
            for g, i, b, y, c, ms in pool.map(evaluate, ev.jobs(runs)):
                scores.append(y)
                base.append(b)
                if c["rerun"]:
                    print(g, i, b, y, dict(c), flush=True)
                for k in ("terminal", "end_code", "ply"):
                    c.pop(k, None)
                totals.update(c)
                times.extend(ms)
            print(
                "119",
                Counter(base),
                "140",
                Counter(scores),
                stats.report.summary(scores, base, 4),
            )
    print(dict(totals))
    if times:
        print(
            "web decisions incl. rotations",
            len(times),
            "ms",
            np.quantile(times, [0.5, 0.95, 1]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--archive", dest="archive", action="append", nargs=3)
    p.add_argument("--run", dest="runs", action="append", nargs=2)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
