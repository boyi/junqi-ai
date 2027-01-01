"""Two continuations on the actual board and, where possible, a two-slot swap."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch

from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup
from junqi.search import branch_value as policy
from junqi.search.evidence import Evidence, combat
from junqi.search.sampling import token_support
from scripts import entry_pairs as paired

ev = paired.ev
POOLS = {**paired.POOLS, "extra": (4503143, 2048), "new": (4500145, 2048)}


def scan(actor, own, first, h):
    mem = Memory(own, 0, first)
    back = Memory(own[::-1], 1, first ^ 1)
    for t, e in enumerate(h):
        old = tuple(e[1:3])
        if not e[0] and policy.candidate(mem.board, mem.quiet, old):
            v = mem.decision()
            if v != back.decision():
                raise ValueError("rotation changed view")
            if pair := policy.propose(actor, v, old):
                yield t, v, pair
        mem.push(e)
        back.push(reverse(e))


def flip(b, v, attack):
    """Referee only. Swap one mine and one weaker officer or engineer."""
    i, j = attack
    e = Evidence(v.history)
    if e.at[j] != j or -b[j] not in e.options[j]:
        raise ValueError("expected original target")
    slots = token_support(e)
    for k in sorted(slots):
        if -b[j] not in slots[k] or -b[k] not in slots[j]:
            continue
        weak = -b[k] if b[j] == -11 else -b[j]
        if -11 in (b[k], b[j]) and combat(v.board[i], weak) == 1:
            a = b.copy()
            a[k], a[j] = a[j], a[k]
            return a
    return None


def outcome(board, pair, line):
    """A private label, never provided to the agent."""
    if tuple(line[0][1:3]) != pair.attack:
        raise ValueError("wrong attack")
    if board[pair.attack[1]] == -11:
        if line[0][3] != 2:
            raise ValueError("expected lost fight")
        return 0
    if line[0][3] != 1:
        return 1
    return 2 if paired.labels(line, 1)[2] else 3


def schedule(b, first, h, a):
    return [paired.Branch(b, first, h, a, seat) for seat in (0, 1)]


def verified(b, first, prefix, runs):
    line, y = runs[0].result()
    if runs[1].result() != (line, y) or ev.arena.result(b, first, prefix + line) != y:
        raise ValueError("different continuation or referee result")
    return line, y


@torch.no_grad()
def batch(jobs):
    actor = ev.web.player.actor
    rows, pending, branches = [], [], []
    for n, r in jobs:
        b, first, h = r["initial"], r["first"], r["events"]
        base = ev.arena.result(b, first, h)
        row = {"game": n, "base": base}
        rows.append(row)
        found = next(scan(actor, private_setup(b, 0), first, h), None)
        if found is None:
            continue
        t, v, pair = found
        old = tuple(h[t][1:3])
        row.update(
            at=t,
            pair=asdict(pair),
            x=policy.features(ev.web.player, v, pair),
            direct=old == pair.attack,
        )
        alt = schedule(b, first, h[:t], pair.other(old))
        branches.extend(alt)
        swap = flip(b, v, pair.attack)
        extra = []
        if swap:
            for m in (pair.attack, pair.wait):
                runs = schedule(swap, first, h[:t], m)
                extra.append(runs)
                branches.extend(runs)
        pending.append((row, r, pair, alt, swap, extra))
    paired.finish(actor, branches)
    for row, r, pair, alt, swap, extra in pending:
        b, first, h, t = r["initial"], r["first"], r["events"], row["at"]
        line, y = verified(b, first, h[:t], alt)
        a, w = (row["base"], y) if row["direct"] else (y, row["base"])
        label = outcome(b, pair, h[t:] if row["direct"] else line)
        row.update(y=[label, a, w], suffix=line)
        if swap:
            (attack, x), (wait, z) = [
                verified(swap, first, h[:t], runs) for runs in extra
            ]
            k = outcome(swap, pair, attack)
            if not (min(k, label) == 0 and max(k, label) >= 2):
                raise ValueError("swap did not change assault outcome")
            row.update(extra=[k, x, z], lines=[attack, wait])
    return rows


def blocks(source, split):
    seed, count = POOLS[split]
    stream = paired.intent_plain.jobs(source, count, seed)
    while block := list(islice(stream, 64)):
        yield block


def run(source, output, split, workers):
    counts = Counter()
    with (
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for block in pool.map(batch, blocks(source, split), chunksize=1):
            for row in block:
                print(json.dumps(row, separators=(",", ":")), file=f)
                counts["games"] += 1
                if "at" in row:
                    counts["direct" if row["direct"] else "quiet"] += 1
                    counts["swaps"] += int("extra" in row)
            f.flush()
            if counts["games"] % 1024 == 0:
                print(counts, flush=True)
    if counts["games"] != 2 * POOLS[split][1]:
        raise ValueError("incomplete sample")
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=tuple(POOLS))
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
