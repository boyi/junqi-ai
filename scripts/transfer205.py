"""Look for the same motif outside 191. Earlier training records are exploratory."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from junqi.search import tempo205 as policy
from scripts import archive204, audit205, samples203
from scripts.fresh198 import games, player
from scripts.save_worlds import Prefix


def examine(v, old, counts):
    i, j = old
    d = policy.Defence(v)
    outcomes = {policy.combat(v.board[i], r) for r in d.guard.known[j]}
    if 3 not in outcomes:
        return False
    counts["trade_possible"] += 1
    (other,) = {x for x, _ in v.actions} - {i}
    if not policy.collapse(d, old, other):
        return False
    counts["witness"] += 1
    if 2 in outcomes:
        counts["can_also_die"] += 1
    if d.guard.forced or d.guard.probes or d.guard.danger:
        counts["urgent"] += 1
    safe = [
        m
        for m in v.actions
        if m[0] == other
        and m[1] in policy.CAMPS
        and policy.coverage_status(v.board, d.masks, v.quiet, m, 2, 16000) is True
    ]
    if safe:
        counts["can_shelter"] += 1
        contacts = [policy.moves(policy.after(list(v.board), *m), 0) for m in safe]
        if any(
            old in legal and (m[1], j) in legal
            for m, legal in zip(safe, contacts, strict=True)
        ):
            counts["double"] += 1
    return True


def candidates(root, counts):
    for n, (batch, b, f, h) in enumerate(samples203.references(root)):
        counts["games"] += 1
        for seat in (0, 1):
            a, t, line = games.orient(b, f, h, seat)
            for k, v, old in archive204.decisions(a, t, line):
                if not v.board[old[1]] and not policy.vacant(v):
                    continue
                if not policy.screening(v, old):
                    continue
                kind = "contact" if v.board[old[1]] else "quiet"
                counts[kind] += 1
                if kind == "contact" and examine(v, old, counts):
                    if line[k][3] == 3:
                        counts["actual_trade"] += 1
                        if (
                            k + 2 == len(line)
                            and games.ev.arena.result(a, t, line) == 0
                        ):
                            counts["lost_next"] += 1
                    again = player().step(private_setup(a, 0), 0, t, line[:k])[0]
                    counts["same_cold_move"] += int(tuple(again) == old)
                choice = audit205.offer(v, old)
                if choice is not None:
                    counts["offers_" + kind] += 1
                    yield (batch, n, seat, k + 1), a, t, line[:k], old, choice


def investigate(job):
    key, a, t, h, old, choice = job
    own = private_setup(a, 0)
    v = policy.reconstruct(own, 0, t, h)
    audit205.confirm(v, old, choice, a, t, h)
    base = player()
    before = base.step(own, 0, t, h)[0]
    after = policy.Player(base).step(own, 0, t, h)[0]
    print(key, old, getattr(choice, "move", choice), before, after, flush=True)
    record = {"key": key, "old": old, "before": before, "after": after}
    if before != after:
        for name, move in (("control", before), ("candidate", after)):

            def make(name=name):
                bot = base if name == "control" else policy.Player(base)
                return Prefix(bot, h, 0), Prefix(base, h, 1)

            events, y, *_ = games.verified(a, t, make)
            if events[: len(h)] != h or tuple(events[len(h)][1:3]) != tuple(move):
                raise ValueError("bad replay")
            record[name] = {"score": y, "tail": events[len(h) :]}
            print(name, y, len(events), flush=True)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(1)
    counts = Counter()
    jobs = list(candidates(args.root, counts))
    print(counts, flush=True)
    games.write(args.out, args.workers, investigate, jobs)
