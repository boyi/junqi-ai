"""Cross-check defences, masked decisions and executable policy trajectories."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
from junqi._engine import Game, moves

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import checked_entry
from junqi.search.evidence import combat
from scripts import active_check, entry_audit
from scripts import intercept_check as audit
from scripts import officer_search as search

ev, policy = search.ev, search.policy


def covers(s, m, depth):
    """Budget-independent AND/OR check. First try attacks near our flag."""
    if depth == 1:
        return active_check.covered(s, m)
    for _, q in audit.ck.advance(s, m):
        if q.quiet >= 70:
            continue
        attacks = list(audit.ck.replies(q))
        if any(q.board[j] == 12 for (_, j), _ in attacks):
            return False
        attacks.sort(key=lambda x: (x[0][1] < 50, q.board[x[0][1]] == 0))
        for a, rs in attacks:
            for _, r in audit.ck.advance(q, a, rs):
                legal = moves(r.board, 0)
                if not legal:
                    return False
                if r.quiet >= 70:
                    continue
                legal.sort(
                    key=lambda b: (r.board[b[1]] != -12, b[1] != a[1], b[1] >= 45)
                )
                if not any(covers(r, b, depth - 1) for b in legal):
                    return False
    return True


def blind(v, q, cutoff):
    """Hold the entire observation fixed and vary success versus a mine."""
    i, j = q.old
    ranks = audit.ck.position(v).known[j]
    weaker = min(r for r in ranks if combat(v.board[i], r) == 1)
    h = list(map(policy.follow.event, v.history))
    for rank in (weaker, 11):
        army = audit.rail.sample(v, j, rank)
        for seat in (0, 1):
            b = [-r for r in reversed(army)] if seat else army
            first = h[0][0] ^ seat
            own = private_setup(b, seat)
            game = Game(b, first)
            history = []
            for e in h:
                y = game.step(rotate(e[1:3], seat))
                if tuple(reverse(y) if seat else y) != e:
                    raise ValueError("different prefix")
                history.append(y)
            if game.is_terminal() or reconstruct(own, seat, first, history) != v:
                raise ValueError("changed view")
            move, state = policy.Player(ev.web.player).step(own, seat, first, history)
            expected = q.move if q.accepts("pressure") else q.old
            if rotate(move, seat) != expected or state.offer != q:
                raise ValueError("decision depended on hidden ranks")
            move, state = checked_entry.Checked(ev.web.player).step(
                own, seat, first, history
            )
            if rotate(move, seat) != (q.old if cutoff else q.move) or state.offer != q:
                raise ValueError("changed decision on hidden replacement")
            if game.step(rotate(q.old, seat))[3] != (2 if rank == 11 else 1):
                raise ValueError("wrong counterfactual")


def validate(r, h, row, v, q):
    b, first = r["board"], r["first"]
    t = row["at"]
    if (
        json.loads(json.dumps(asdict(q))) != row["offer"]
        or tuple(h[t][1:3]) != q.old
        or row["control"] != h[t:]
        or [m for m in policy.MODES if q.accepts(m)] != row["accepted"]
    ):
        raise ValueError("inconsistent proposal")
    for arm, key in (("single", "once"), ("cover", "score")):
        line = h[:t] + row[arm]
        if tuple(line[t][1:3]) != q.move or ev.arena.result(b, first, line) != row[key]:
            raise ValueError("invalid trajectory")
    stats = entry_audit.verify(policy.follow.inspect(v, q.old))
    s = audit.ck.position(v)
    if not covers(s, q.move, q.depth):
        raise ValueError("uncovered defence")
    status = checked_entry.verdict(v, q)
    if status is True:
        raise ValueError("unexpected original defence")
    stats["cutoff"] = int(status is None)
    if covers(s, q.old, q.depth):
        if status is not None:
            raise ValueError("incorrect rejection of original")
        stats["old_unbounded"] += 1
    own = private_setup(b, 0)
    turns = []
    for k in range(1, q.depth):
        u = t + 2 * k
        if u >= len(line):
            break
        root = reconstruct(own, 0, first, line[:u])
        m = tuple(line[u][1:3])
        if not covers(audit.ck.position(root), m, q.depth - k):
            raise ValueError("lost continuation")
        turns.append([u, q.depth - k, list(m)])
    if turns != row["turns"]:
        raise ValueError("incorrect defence trace")
    blind(v, q, stats["cutoff"])
    stats.update(offers=1, rotations=4, continuations=len(turns))
    return stats


@torch.no_grad()
def check(item):
    (g, i, r, arc), row, replay = item
    h, y = ev.baseline(r, arc)
    t = row["at"]
    v = reconstruct(private_setup(r["board"], 0), 0, r["first"], h[:t])
    q = policy.propose(ev.web.player, v, tuple(h[t][1:3]))
    if not q or y != row["base"]:
        raise ValueError("invalid intervention")
    stats = validate(r, h, row, v, q)
    if replay:
        line, z, trigger, turns = search.both(r, "pressure")
        use = q.accepts("pressure")
        if (line, z, trigger) != (
            h[:t] + row["cover"] if use else h,
            search.result(row, "pressure"),
            (t, q),
        ):
            raise ValueError("model did not execute the expected line")
        if json.loads(json.dumps(turns)) != (row["turns"] if use else []):
            raise ValueError("changed continuation")
        player = checked_entry.Checked(ev.web.player)
        expect = (h, y) if stats["cutoff"] else (h[:t] + row["cover"], row["score"])
        for seat in (0, 1):
            if ev.arena.play(player, r["board"], r["first"], seat) != expect:
                raise ValueError("unexpected play after coverage check")
        stats["replayed"] += 1
    return g, i, stats


def run(source, archive, runs, workers, replay):
    counts = Counter()
    selected = []
    rows = []
    abstain = set()
    with source.open() as f:
        for job, row in zip(
            ev.data.jobs(archive, runs), map(json.loads, f), strict=True
        ):
            if job[:2] != (row["group"], row["game"]):
                raise ValueError("different order")
            rows.append(row)
            if "at" in row:
                selected.append((job, row, replay))
            elif "score" in row or "offer" in row:
                raise ValueError("missing move")
    with ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool:
        for g, i, result in pool.map(check, selected):
            counts.update(result)
            if result["cutoff"]:
                abstain.add((g, i))
            print(g, i, dict(result), flush=True)
    print(dict(counts))
    base = [r["base"] for r in rows]
    for mode in ("cover", "pressure", "risk"):
        scores = []
        n = 0
        for r in rows:
            if mode in r.get("accepted", ()) and (r["group"], r["game"]) not in abstain:
                scores.append(r["score"])
                n += 1
            else:
                scores.append(r["base"])
        print(
            "checked",
            mode,
            n,
            Counter(scores),
            ev.web.stats.report.summary(scores, base, 4),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    search.inputs(p)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
