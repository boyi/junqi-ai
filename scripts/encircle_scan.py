"""Discover the first public proof without supplying any opposing ranks."""

from junqi.envs.game import Memory
from junqi.search import encircle


def first_plan(own, first, h, stats=None):
    mem = Memory(own, 0, first)
    for k, e in enumerate(h):
        if not e[0] and encircle.eligible(mem.board, mem.moved):
            usage = []
            v = mem.decision()
            proof = encircle.start(v, tuple(e[1:3]), usage=usage)
            if stats is not None and usage:
                stats["roots"] += 1
                stats["spent"] += sum(n for _, n in usage)
            if proof:
                return k, proof
        mem.push(e)
