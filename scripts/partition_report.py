"""Validate conditional attacks, both physical seats and scored game pairs."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from scripts import partition_check as ck
from scripts import partition_eval as pe
from scripts import partition_window as window
from scripts import return_audit

arena = pe.arena
cover = pe.cover
MODES = (*cover.MODES, "window")


def games(runs, primary, extended):
    data = pe.ev.jobs(pe.ev.datasets(runs))
    with primary.open() as f, extended.open() as g:
        yield from zip(data, map(json.loads, f), map(json.loads, g), strict=True)


def path(r, d):
    return r["events"][: d["at"]] + d["suffix"] if d else r["events"]


def score(r, h):
    s = arena.result(r["board"], r["first"], h)
    other = arena.result(
        [-x for x in reversed(r["board"])],
        1 - r["first"],
        [list(reverse(e)) for e in h],
    )
    if s + other != 1:
        raise ValueError("wrong score in other seat")
    return s


def verify_response(actor, own, r, c, d):
    t = d["at"]
    h = path(r, d)
    follow = d["follow"]
    if len(h) <= t + 2:
        if follow is not None:
            raise ValueError("phantom follow-up")
        return False
    old, m = map(tuple, follow)
    v = reconstruct(own, 0, r["first"], h[: t + 2])
    if (
        tuple(h[t + 2][1:3]) != m
        or cover.finish(actor, v, old, c) != m
        or not ck.safe(ck.position(v), m)
    ):
        raise ValueError("unsupported defensive reply")
    return m != old


def verify_window(actor, own, r, original, extended):
    h = path(r, extended)
    before = path(r, original)
    steps = extended["adjustments"]
    if not steps:
        if h != before:
            raise ValueError("window changed without an adjustment")
        return
    t = original["at"]
    first = steps[0][0]
    if h[:first] != before[:first] or steps[0][1] != before[first][1:3]:
        raise ValueError("misaligned adjustment")
    changed = window.chains(h, steps)
    until = t + 4
    for k in range(t + 2, len(h), 2):
        v = reconstruct(own, 0, r["first"], h[:k])
        move = tuple(h[k][1:3])
        defence = cover.Defence(v)
        for old, new, depth in changed.pop(k, ()):
            if old == new or old not in v.actions or new not in v.actions:
                raise ValueError("wrong adjusted move")
            if depth == 3:
                if k > t + 8 or window.extend(actor, v, old) != new:
                    raise ValueError("unwarranted extension")
                until = k + 6
            elif (
                depth not in (1, 2)
                or k + depth * 2 != until
                or defence.check([old], depth, True)
                or not defence.check([new], depth, True)
            ):
                raise ValueError("inconsistent commitment")
        if k < until and not defence.check([move], (until - k) // 2, True):
            raise ValueError("unprotected continuation")
    if changed or extended["score"] == 0 and len(h) <= until:
        raise ValueError("lost in a promised window")


def expected(version, r, offers, mode, d):
    first = next((k for k, q in offers.items() if q.accept(mode)), None)
    if first != (d or {}).get("at"):
        # An earlier pending plan can veto a suggested defence. Reproduce it
        # from the opening instead of trusting a missing or delayed change.
        _, accepted, _, h, _ = pe.play(version, r, mode, offers)
        if (len(accepted.root.history) if accepted else None) != (d or {}).get(
            "at"
        ) or h != path(r, d):
            raise ValueError("wrong first intervention")
    return d


def realized(c, board):
    """Referee only, after both policies ran. No true rank in the output."""
    s = ck.position(c.root)
    at = ck.Evidence(c.root.history).at
    for d in c.risks:
        rank = -board[at[d.cell]]
        if rank not in d.support:
            raise ValueError("real army outside public support")
        if rank not in d.ranks:
            continue
        fixed = ck.State(s.board, {**s.known, d.cell: frozenset({rank})}, s.quiet)
        tree = ck.refute(fixed, c.old)
        lines = ck.exercise(board, c.root, c.old, tree, 0)
        if not lines or lines != ck.exercise(board, c.root, c.old, tree, 1):
            raise ValueError("real refutation changed seats")
        return "via_flag" if all(line[-1][3] == 4 for line in lines) else "via_blockade"
    if c.unavoidable:
        raise ValueError("unconditional certificate failed")
    return "unconfirmed"


@torch.no_grad()
def compare(job):
    (g, i, version, r), primary, extended = job
    if any((z["group"], z["game"]) != (g, i) for z in (primary, extended)):
        raise ValueError("different game")
    own = private_setup(r["board"], 0)
    actor = pe.controller(version).actor
    offers = pe.screen(actor, own, r["first"], r["events"])
    if (
        json.loads(json.dumps([pe.describe(c) for c in offers.values()]))
        != primary["offers"]
    ):
        raise ValueError("different offers")
    trials = primary["trials"]
    if set(trials) - set(cover.MODES):
        raise ValueError("unknown trial")
    main = trials.get("belief")
    if (main or {}).get("at") != extended.get("at"):
        raise ValueError("different window trigger")
    if main:
        verify_window(actor, own, r, main, extended)
    elif set(extended) != {"group", "game"}:
        raise ValueError("extra window")
    if score(r, r["events"]) != r["score"]:
        raise ValueError("wrong control")
    results = {}
    by_turn = {}
    seen = {}
    before = None
    for mode in MODES:
        d = (
            (extended if main else None)
            if mode == "window"
            else expected(version, r, offers, mode, trials.get(mode))
        )
        if d is None:
            continue
        t = d["at"]
        c = offers[t]
        h = path(r, d)
        if (
            tuple(h[t][1:3]) != c.move
            or d["score"] != score(r, h)
            or (d["score"] == 0 and len(h) <= t + 4)
        ):
            raise ValueError("incorrect outcome")
        if t not in by_turn:
            by_turn[t] = ck.verify(c)
            by_turn[t][realized(c, r["board"])] += 1
        count = Counter(by_turn[t])
        if mode == "window":
            count["adjusted"] += bool(extended["adjustments"])
        else:
            if seen.setdefault(t, h) != h:
                raise ValueError("identical policy prefix led to different play")
            count["follow"] += verify_response(actor, own, r, c, d)
        count["one_source"] += len({i for i, _ in c.root.actions}) == 1
        count["unavoidable"] += c.unavoidable
        count["can_hold_three"] += c.holds_three
        count["short_loss_before"] += r["score"] == 0 and len(r["events"]) <= t + 4
        count["changed"] += 1
        if mode in ("belief", "window"):
            if before is None:
                before = return_audit.labels(own, r["first"], r["events"])
            a = before
            b = return_audit.labels(own, r["first"], h)
            for key in a.keys() | b.keys():
                if a[key] != b[key]:
                    count["delta_" + key] += b[key] - a[key]
        results[mode] = (d["score"], count)
    return results


def run(runs, primary, extended, output, workers):
    arena.search.setup()
    work = list(games(runs, primary, extended))
    batches = defaultdict(list)
    with ProcessPoolExecutor(workers, initializer=arena.search.setup) as pool:
        for n, (((g, _, version, r), _, _), result) in enumerate(
            zip(work, pool.map(compare, work, chunksize=4), strict=True), 1
        ):
            name = "fresh" if g == "132" else version
            batches[name].append((r["score"], result))
            if n % 128 == 0:
                print(n, flush=True)
    report = {}
    for key, rows in batches.items():
        base = [s for s, _ in rows]
        report[key] = {}
        for mode in ("base", *MODES):
            totals = Counter()
            scores = []
            for s, d in rows:
                value, count = d.get(mode, (s, {}))
                scores.append(value)
                totals.update(count)
            stats = arena.replan_eval.summary(scores, base, 4)
            stats["wdl"] = [scores.count(x) for x in (1, 0.5, 0)]
            print(key, mode, stats, totals["changed"])
            report[key][mode] = {**stats, "audit": totals}
    with output.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    p.add_argument("primary", type=Path)
    p.add_argument("extended", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
