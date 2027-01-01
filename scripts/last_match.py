"""Full matches against 140. Only paths with no possible edit can reuse the reference."""

import argparse
from functools import partial
from pathlib import Path

from junqi.envs.game import Memory
from junqi.search import last_bomb as bomb
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import reexposure_strict as strict


def scan(change, own, first, h):
    mem = Memory(own, 0, first)
    for event in h:
        side, x, j = event[:3]
        # Only test the policy on the recorded choice, before its outcome.
        if (
            not side
            and bomb.eligible(mem.board, (x, j))
            and change(mem.decision(), (x, j))
        ):
            return True
        mem.push(event)
    return False


POLICIES = {k: partial(bomb.Player, mode=k) for k in bomb.MODES}
POLICIES["covered"] = bomb.Covered


def tracked(policy, seen):
    # Every policy goes through the same step() and differs only at change().
    def make(base):
        decide = policy(base).change

        class Trace(bomb.Player):
            def change(self, v, m):
                alt = decide(v, m)
                if bomb.eligible(v.board, m):
                    if seen.setdefault((v, m), alt) != alt:
                        raise ValueError("decision depends on context")
                elif alt is not None:
                    raise ValueError("unscanned move")
                return alt

        return Trace(base)

    return make


def run(job, *, original=False, separate=False):
    names = bomb.MODES if original else tuple(POLICIES)
    rows = {}
    for name in names:
        if name in rows:
            continue
        seen = {}
        policy = POLICIES[name] if separate else tracked(POLICIES[name], seen)
        rows[name] = strict.run(job, policy=policy, scan=scan)
        if separate:
            continue
        # A first difference must be on this path. Include vetoes, both physical
        # seats and the scan of the original line even when it had no change.
        for other in names:
            if other not in rows:
                agent = POLICIES[other](games.ev.web.player)
                if all(agent.change(v, m) == a for (v, m), a in seen.items()):
                    rows[other] = rows[name]
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument(
        "--original", action="store_true", help="only the three initial policies"
    )
    p.add_argument(
        "--separate", action="store_true", help="rerun each policy independently"
    )
    args = p.parse_args()
    games.write(
        args.output,
        args.workers,
        partial(run, original=args.original, separate=args.separate),
        match.source([args.source]),
    )
