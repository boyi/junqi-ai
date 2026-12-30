"""Retrospective variant for contested camps. Kept separate from frozen 088."""

from dataclasses import replace

from junqi.envs.game import CAMPS
from junqi.search.paired_plan import PairedSearch, feature, progress
from junqi.search.paired_reply import COUNT


def cover(old, pairs):
    """Break a tie on unanswered attacks only where the opponent also blocks access."""
    if len(pairs) != COUNT:
        raise ValueError("incomplete comparison")
    if old[1] not in CAMPS:
        return False
    denied = [
        p
        for p in pairs
        if len(p.right.trace) > 1
        and p.right.trace[1][2] == old[1]
        and not feature(p.right, "probe_possible")
    ]

    def balance(group):
        return sum(progress(p.left) - progress(p.right) for p in group)

    return (
        len(denied) * 2 >= COUNT
        and balance(pairs) == 0
        and balance(denied) > 0
        and all(feature(p.left, "points") >= feature(p.right, "points") for p in pairs)
    )


class Cover(PairedSearch):
    """For offline regression play only. No change to the registered models."""

    def review(self, actor, v, old, prior, prepared=None):
        d = super().review(actor, v, old, prior, prepared)
        if d.pairs and not d.interrupt and cover(old, d.pairs):
            return replace(d, interrupt=True)
        return d
