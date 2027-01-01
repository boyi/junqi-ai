"""Post-hoc diagnostic only. A rescue can uncover a second target down a rail."""

import argparse
from pathlib import Path

from junqi._engine import moves

from junqi.search.evidence import Evidence, combat
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.sampling import supported
from scripts.margin_rows import unpack
from scripts.raid_report import group


def opened(v, q):
    """Map each possible new attack to whether every compatible rank survives."""
    check(v)
    gap = q.new[0]
    if gap < 30 or q.old[0] == gap:
        return {}
    b = after(list(v.board), *q.new)
    known = supported(Evidence(v.history))
    result = {}
    for i, ranks in known.items():
        if i < 30 or not v.moved[i]:
            continue
        # Use ordinary officer movement so engine cannot assign engineer-only turns.
        b[i] = -2
        for x, j in moves(b, 1):
            if x != i or b[j] <= 0 or j == q.new[1] or j < 40:
                continue
            if not (i % 5 == gap % 5 == j % 5 or i // 5 == gap // 5 == j // 5):
                continue
            if not min(i, j) < gap < max(i, j):
                continue
            good = {r for r in ranks if combat(r, b[j]) in (1, 4)}
            if good:
                result[i, j] = good == ranks
        b[i] = v.board[i]
    return result


def review(items):
    for r in items:
        if "other" not in r:
            continue
        v, q = unpack(r)
        targets = opened(v, q)
        if not targets:
            continue
        h = r["suffix"]
        actual = len(h) > 1 and tuple(h[1][1:3]) in targets and h[1][3] in (1, 4)
        yield (r["game"], any(targets.values()), actual, r["other"] - r["base"])


def report(name, items):
    found = list(review(items))
    diff = [d for _, _, _, d in found]
    print(
        name,
        "games",
        len(found),
        "certain",
        sum(x[1] for x in found),
        "taken",
        sum(x[2] for x in found),
        "higher/lower",
        sum(d > 0 for d in diff),
        sum(d < 0 for d in diff),
        "gain",
        sum(diff),
        "score changes",
        [(n, d) for n, _, _, d in found if d],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("rescues", nargs=3, type=Path)
    for path, tag in zip(p.parse_args().rescues, ("158", "159", "160"), strict=True):
        report(tag, group(path, tag))
