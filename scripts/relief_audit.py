"""Reproduce decisions under compatible assignments, and count full-game casualties."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.models import relief as model
from junqi.search import relief
from scripts import relief_rows as data
from scripts import relief_search as search
from scripts import rival_audit as audit

trial = audit.trial
ev = trial.ev


def setup(folder, weights):
    global net
    trial.setup(folder)
    net = model.load(weights, "conditional")


def tally(b, f, h):
    m = Memory(private_setup(b, 0), 0, f)
    counts = Counter()
    for t, e in enumerate(h):
        if not e[0] and not e[3] and t + 1 < len(h):
            counts["quiet"] += 1
            if h[t + 1][3] in (1, 3) and audit.lost(b, m.decision(), e[1:3], h, t):
                counts["lost"] += 1
                if h[t + 1][3] == 3:
                    counts["bombed"] += 1
                elif not (
                    t + 2 < len(h)
                    and h[t + 2][2] == h[t + 1][2]
                    and h[t + 2][3] in (1, 3)
                ):
                    counts["unanswered"] += 1
        m.push(e)
    return counts


def variants(v, first, h, old, q, x):
    actor = ev.web.player.actor
    s = audit.ck.position(v)
    _, z = next(audit.ck.advance(s, old))
    choices = [
        (i, rs)
        for (i, j), rs in audit.ck.replies(z)
        if j == q.target and any(r > z.board[j] for r in rs)
    ]
    i, rs = max(choices, key=lambda pair: len(pair[1]))
    count = 0
    for rank in sorted({min(rs), max(rs)}):
        army = audit.rail_check.sample(v, i, rank)
        for args in audit.unchanged(v, army, first, h):
            u = reconstruct(*args)
            found = relief.offer(actor, trial.model, u, old)
            if found != q or model.encode(actor, trial.model, u, old, found)[0] != x:
                raise ValueError("hidden labels changed inputs")
            count += 1
    if not audit.verify.covers(s, q.move, q.depth) or (
        q.depth < 3 and audit.verify.covers(s, old, q.depth + 1)
    ):
        raise ValueError("lost defence depth")
    return count


def check(job):
    (item, r), saved, replay = job
    g, i, b, f, h = item
    if data.build((item, r)) != saved:
        raise ValueError("wrong features or labels")
    before = tally(b, f, h)
    stats = Counter(games=1)
    hit = data.fast.find(private_setup(b, 0), f, h)
    second = line = h
    if "at" in r:
        t, q = hit
        if r["at"] != t:
            raise ValueError("skipped earlier decision")
        old = tuple(h[t][1:3])
        v = reconstruct(private_setup(b, 0), 0, f, h[:t])
        x = saved["x"]
        a = audit.verify_mass(v, old)
        z = audit.verify_mass(v, q.move, q.move[1])
        if (
            abs(a[q.target] - q.before) > 1e-5
            or abs(sum(z.values()) - q.residual) > 1e-5
        ):
            raise ValueError("wrong alarm")
        stats["views"] = variants(v, f, h[:t], old, q, x)
        stats["offers"] = 1
        expected = net.margin(x) > model.MARGIN
        if net.accept(ev.web.player.actor, trial.model, v, old, q) != expected:
            raise ValueError("policy mismatch")
        if expected:
            line = h[:t] + r["suffix"]
            stats["changes"] = 1
            stats["immediate_before"] = int(audit.lost(b, v, old, h, t))
            stats["immediate_after"] = int(audit.lost(b, v, q.move, line, t))
        rule = relief.keep_counter(ev.web.player.actor, trial.model, v, old, q)
        if rule != bool(relief.uncovered(torch.tensor(saved["x"]))):
            raise ValueError("uncovered rule mismatch")
        if rule:
            second = h[:t] + r["suffix"]
            stats["rule_changes"] = 1
            stats["rule_immediate_before"] = int(audit.lost(b, v, old, h, t))
            stats["rule_immediate_after"] = int(audit.lost(b, v, q.move, second, t))
        if replay:
            if rule != expected and search.replay(b, f, relief.keep_counter) != (
                second,
                r["score"] if rule else r["base"],
            ):
                raise ValueError("different counter policy result")
            if search.replay(b, f, net.accept) != (
                line,
                r["score"] if expected else r["base"],
            ):
                raise ValueError(f"unexpected policy result {g} {i}")
            stats["replayed"] = 1
    elif hit:
        if not r.get("pending") or search.replay(b, f, lambda *_: True) != (
            h,
            r["base"],
        ):
            raise ValueError("unexplained decision")
        stats["pending"] = 1
    elif r.get("pending"):
        raise ValueError("unexpected plan")
    after = before if line is h else tally(b, f, line)
    rule_result = (
        before if second is h else after if second == line else tally(b, f, second)
    )
    for label, c in (("before", before), ("after", after), ("rule", rule_result)):
        stats.update({f"{label}_{k}": v for k, v in c.items()})
    return stats


def run(folder, weights, source, report, features, parts, workers, replay):
    stats = Counter()
    stream = data.inputs(source, report, None, parts)
    with (
        features.open() as f,
        ProcessPoolExecutor(
            workers, initializer=setup, initargs=(folder, weights)
        ) as pool,
    ):
        jobs = (
            (item, row, replay)
            for item, row in zip(stream, map(json.loads, f), strict=True)
        )
        for s in pool.map(check, jobs):
            stats.update(s)
            if stats["games"] % 64 == 0:
                print(stats["games"], stats["views"], flush=True)
    print(dict(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "weights", "source", "report", "features"):
        p.add_argument(k, type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(trial.data.SPLITS))
    p.add_argument("--replay", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
