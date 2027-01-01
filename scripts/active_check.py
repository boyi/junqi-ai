"""Recheck retained movers without Rust search, then remove the commitment."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from junqi._engine import Game, moves

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import active
from scripts import active_eval as ev
from scripts import intercept_check as audit

ck = audit.ck


def covered(s, move):
    """Fast third round. Two disjoint one-step roads survive any single move."""
    for _, q in ck.advance(s, move):
        if q.quiet >= 70:
            continue
        exits = [
            (i, j)
            for i, j in moves(q.board, 0)
            if abs(i // 5 - j // 5) + abs(i % 5 - j % 5) == 1
        ]
        if not any(i != k and j != h for i, j in exits for k, h in exits):
            return ck.safe(s, move)
        # Even with two exits the opponent might just take the flag.
        b = q.board.copy()
        for k, ranks in q.known.items():
            b[k] = -min(ranks)
        if any(b[j] == 12 for _, j in moves(b, 1)):
            return False
    return True


def certify(s, move, depth, *, extra=True):
    """Check all public outcomes. Return branch counts or None on failure."""
    counts = Counter()
    for _, q in ck.advance(s, move):
        if q.quiet >= 70:
            continue
        for a, rs in ck.replies(q):
            if q.board[a[1]] == 12:
                return None
            for _, r in ck.advance(q, a, rs):
                actions = moves(r.board, 0)
                if not actions:
                    return None
                if r.quiet >= 70:
                    continue
                if len({i for i, _ in actions}) < 2:
                    return None
                counts[depth] += 1
                if depth == 1:
                    if extra and not any(covered(r, b) for b in actions):
                        return None
                else:
                    actions.sort(key=lambda b: (b[1] != a[1], r.board[b[1]] != 0))
                    for b in actions:
                        children = certify(r, b, depth - 1, extra=extra)
                        if children is not None:
                            counts.update(children)
                            break
                    else:
                        return None
    return counts


def blind(actor, v, change):
    known = ck.position(v).known
    sources = [i for i in known if len(known[i]) > 1]
    if not sources:
        return Counter(fixed=1)
    last = v.history[-1][2]
    k = min(sources, key=lambda i: (i != last, -len(known[i]), i))
    h = list(map(active.p.event, v.history))
    for rank in (min(known[k]), max(known[k])):
        b = audit.rail.sample(v, k, rank)
        for seat in (0, 1):
            initial = [-x for x in b[::-1]] if seat else b
            first = h[0][0] ^ seat
            game = Game(initial, first)
            events = []
            for e in h:
                y = game.step(rotate(e[1:3], seat))
                if tuple(reverse(y) if seat else y) != tuple(e):
                    raise ValueError("incompatible assignment")
                events.append(y)
            u = reconstruct(private_setup(initial, seat), seat, first, events)
            if u != v or game.is_terminal():
                raise ValueError("changed observation")
            if active.propose(actor, u, change.old) != change:
                raise ValueError("assignment affected decision")
    return Counter(contrast=1, last=int(k == last), runs=4)


def depleted(values, suffix, score):
    return any(n < 2 for n in values) or (not score and len(suffix) <= 4)


@torch.no_grad()
def compare(job):
    (g, i, r, row), rec = job
    if (g, i) != (rec["group"], rec["game"]):
        raise ValueError("wrong game")
    if "at" not in rec:
        if rec["base"] != rec["score"]:
            raise ValueError("unexplained result")
        return {}, None
    t = rec["at"]
    b, first = r["board"], r["first"]
    own = private_setup(b, 0)
    h, base = ev.baseline(r, row)
    v = ev.observe(own, first, h[:t])
    change = active.propose(ev.web.player.actor, v, tuple(h[t][1:3]))
    suffix = rec["suffix"]
    line = h[:t] + suffix
    if (
        not change
        or base != rec["base"]
        or list(change.old) != rec["old"]
        or list(change.move) != rec["move"]
        or suffix[0] != [0, *change.move, 0, -1, -1]
        or ev.arena.result(b, first, line) != rec["score"]
        or ev.mobility(own, first, h, t) != rec["before"]
        or ev.mobility(own, first, line, t) != rec["after"]
    ):
        raise ValueError("wrong line")
    counts = blind(ev.web.player.actor, v, change)
    proof = certify(ck.position(v), change.move, 2)
    if proof is None:
        raise ValueError("unconfirmed root")
    counts.update(roots=1, first=proof[2], second=proof[1])
    if len(suffix) > 2:
        u = ev.observe(own, first, line[: t + 2])
        if certify(ck.position(u), tuple(suffix[2][1:3]), 1) is None:
            raise ValueError("unconfirmed second move")
    if len(suffix) > 4:
        u = ev.observe(own, first, line[: t + 4])
        if not ck.safe(ck.position(u), tuple(suffix[4][1:3])):
            raise ValueError("unconfirmed final cover")

    # At intervention the 140 state before and after the old move is empty.
    # Force just the new opening move and resume ordinary 140 on both seats.
    prefix = line[: t + 1]
    args = ev.web.player, b, first
    alt, y = ev.arena.play(*args, 0, prefix=prefix)
    if (
        (alt, y) != ev.arena.play(*args, 1, prefix=prefix)
        or ev.arena.result(b, first, alt) != y
        or alt[: t + 2] != line[: t + 2]
        or (alt != line and alt[: t + 5] == line[: t + 5])
    ):
        raise ValueError("inconsistent ablation")
    mid = ev.mobility(own, first, alt, t)
    counts.update(
        changed_again=int(alt != line),
        before=int(depleted(rec["before"], h[t:], base)),
        first_only=int(depleted(mid, alt[t:], y)),
        committed=int(depleted(rec["after"], suffix, rec["score"])),
    )
    return counts, {
        "group": g,
        "game": i,
        "at": t,
        "score": y,
        "movers": mid,
        "suffix": alt[t:],
    }


def run(source, output, archive, runs, workers):
    counts = Counter()
    base, middle, after = [], [], []
    with (
        source.open() as f,
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        records = list(map(json.loads, f))
        jobs = zip(ev.data.jobs(archive, runs), records, strict=True)
        for rec, (stats, alt) in zip(records, pool.map(compare, jobs), strict=True):
            counts.update(stats)
            base.append(rec["base"])
            after.append(rec["score"])
            middle.append(alt["score"] if alt else rec["base"])
            if alt:
                print(json.dumps(alt, separators=(",", ":")), file=out, flush=True)
                print(
                    alt["group"],
                    alt["game"],
                    base[-1],
                    middle[-1],
                    after[-1],
                    flush=True,
                )
    print(dict(counts))
    print(len(base), Counter(base), Counter(middle), Counter(after))
    for x, y in ((middle, base), (after, middle), (after, base)):
        print(ev.web.stats.report.summary(x, y, 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--archive", nargs=3, action="append", default=[])
    p.add_argument("--runs", nargs=2, action="append", default=[])
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
