"""Check machine examples with public combat masks and ordinary legal moves."""

import json
from collections import Counter
from pathlib import Path

from junqi._engine import moves

from junqi.envs.game import CAMPS, reconstruct
from junqi.search import mine_guard
from scripts import partition_check as ck
from scripts import rail_check, route_variants
from scripts.branch_audit import unchanged

CASES = Path("tests/mine_guard_view.json")


def fixtures(path=CASES):
    for item in json.loads(path.read_text()):
        if set(item) != {"tag", "own", "events", "old"} or len(item["own"]) != 30:
            raise ValueError(
                "expected a private setup, public moves, label and proposal"
            )
        h = item["events"]
        yield (
            item["tag"],
            reconstruct([0] * 30 + item["own"], 0, h[0][0], h),
            tuple(item["old"]),
        )


def defend(s, m, depth):
    """Count covered replies. One response must work for every unseen rank
    producing the same public event. Extra possible outcomes are conservative.
    """
    if depth == 1:
        return Counter(last=1) if ck.safe(s, m) else None
    counts = Counter()
    for _, q in ck.advance(s, m):
        if q.quiet >= 70:
            continue
        for attack, ranks in ck.replies(q):
            if q.board[attack[1]] == 12:
                return None
            for _, r in ck.advance(q, attack, ranks):
                options = moves(r.board, 0)
                if not options:
                    return None
                if r.quiet >= 70:
                    continue
                options.sort(key=lambda a: (a[1] != attack[1], a[1] < 45))
                for reply in options:
                    result = defend(r, reply, depth - 1)
                    if result is not None:
                        counts[depth] += 1
                        counts.update(result)
                        break
                else:
                    return None
    return counts


def verify(v, old, move, *, options=mine_guard.options):
    chosen = options(v, old)
    if move not in chosen:
        raise ValueError("not a certified candidate")
    source = v.history[-1][2]
    s = ck.position(v)
    ranks = sorted(s.known[source])
    army = rail_check.sample(v, source)
    if source in CAMPS:
        # The camp is not a rail station. A single forward road step is legal
        # even though the reverse move into an occupied camp is forbidden.
        attacked = ck.position(v)
        attacked.known[source] = frozenset({1})
        tree = ck.refute(attacked, old)
        if not tree:
            raise ValueError("no reply from camp")
        lost = ck.exercise(army, v, old, tree, 0)
        flag = v.board.index(12)
        path = (source, flag - 5)
        if (
            not lost
            or lost != ck.exercise(army, v, old, tree, 1)
            or any(
                len(h) != 4
                or h[1][1:4] != (*path, 1)
                or h[3][1:4] != (flag - 5, flag, 4)
                for h in lost
            )
        ):
            raise ValueError("expected direct mine clearance and flag capture")
    else:
        lost, path = rail_check.demonstrate(v, old, source, army)
    history = route_variants.public(v)
    for rank in ranks:
        b = rail_check.sample(v, source, rank)
        for args in unchanged(v, b, history[0][0], history):
            if options(reconstruct(*args), old) != chosen:
                raise ValueError("hidden rank or seat changed options")
    counts = defend(s, move, 3)
    if counts is None:
        raise ValueError("uncovered reply")
    return {
        "options": len(chosen),
        "ranks": len(ranks),
        "lines": len(lost),
        "path": path,
        "first": counts[3],
        "second": counts[2],
    }


if __name__ == "__main__":
    for tag, v, old in fixtures():
        for m in mine_guard.options(v, old):
            print(tag, m, verify(v, old, m), flush=True)
