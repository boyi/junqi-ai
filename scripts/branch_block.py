"""Repeat the railway study from the defender's information set."""

import argparse
from collections import Counter
from pathlib import Path

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import branch_cut as cut
from scripts import branch_rail, rail_check
from scripts.branch_audit import unchanged, verify

ev = branch_rail.ev


def inspect(v, first, h, old, q):
    s = rail_check.ck.position(v)
    if not verify.covers(s, q.move, q.depth):
        raise ValueError("unsafe continuation")
    counts = Counter()
    # The old move may already have blocked a subset of the new routes.
    retained = cut.after(v, s.known, old).intersection(q.sources)
    if not retained:
        raise ValueError("no route remained after original")
    for source in q.sources:
        ranks = s.known[source]
        for rank in sorted({1, max(ranks)}):
            b = rail_check.sample(v, source, rank)
            for args in unchanged(v, b, first, h):
                u = reconstruct(*args)
                if cut.propose(ev.web.player.actor, u, old) != q:
                    raise ValueError("decision changed with substitution")
                if rank == 1:
                    seat = args[1]
                    board = [-x for x in b[::-1]] if seat else b
                    target = rotate((source, v.history[-1][2]), 1)
                    for m in (old, q.move) if source in retained else (q.move,):
                        hist = branch_rail.after(
                            board, args[2], args[3], rotate(m, seat)
                        )
                        foe = 1 - seat
                        enemy = reconstruct(
                            private_setup(board, foe), foe, args[2], hist
                        )
                        if (target in enemy.actions) != (m == old):
                            raise ValueError("engineer access mismatch")
                counts["inputs"] += 1
    return counts


def run(raw, archive, source):
    ev.web.setup()
    b, first, h, row = branch_rail.position(raw, archive, source)
    prefix = h + row["suffix"][:1]
    army = [-x for x in b[::-1]]
    events = [list(reverse(e)) for e in prefix]
    f = 1 - first
    v = reconstruct(private_setup(army, 0), 0, f, events)
    old = rotate(tuple(row["suffix"][1][1:3]), 1)
    q = cut.propose(ev.web.player.actor, v, old)
    if not q:
        raise ValueError("missing rail defence")
    for args in unchanged(v, army, f, events):
        for agent, expected in (
            (ev.web.player, old),
            (cut.Player(ev.web.player), q.move),
        ):
            a, _ = agent.step(*args)
            if rotate(a, args[1]) != expected:
                raise ValueError("inconsistent defence")
    print("base and cut", rotate(old, 1), rotate(q.move, 1), q)
    print(
        "compatible ranks",
        [sorted(rail_check.ck.position(v).known[i]) for i in q.sources],
    )
    print(inspect(v, f, events, old, q))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw")
    parser.add_argument("archive")
    parser.add_argument("source", type=Path)
    run(**vars(parser.parse_args()))
