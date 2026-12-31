"""Commit to a common attack only with a complete public reply tree."""

from dataclasses import dataclass

from junqi._engine import route_plan
from junqi.envs.game import Action, View, reconstruct, rotate
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import opening, supported

BUDGETS = ((2, 4500), (3, 6000), (4, 10000), (5, 30000))
MOBILE = sum(1 << rank for rank in range(1, 11))
Step = tuple[int, int, int]
Path = tuple[Step, ...]


@dataclass(frozen=True)
class Proof:
    root: View
    depth: int
    choices: dict[Path, Action]

    def move(self, v):
        check(v)
        t = len(self.root.history)
        if v.history[:t] != self.root.history or opening(v) != opening(self.root):
            raise ValueError("stale attack")
        key = tuple(e[1:4] for e in v.history[t:])
        m = self.choices.get(key)
        if m is None or m not in v.actions:
            raise ValueError("missing legal continuation")
        return m


def masks(v):
    check(v)
    known = supported(Evidence(v.history))
    if set(known) != {i for i, x in enumerate(v.board) if x < 0}:
        raise ValueError("history does not match enemy locations")
    ranks = [0] * 60
    for i, rs in known.items():
        ranks[i] = sum(1 << r for r in rs)
    return tuple(ranks)


def search(v, old, ranks, *, precise=True, budgets=BUDGETS, usage=None):
    check(v)
    for depth, budget in budgets:
        tree, spent = route_plan(v.board, ranks, v.quiet, depth, old, budget, precise)
        if usage is not None:
            usage.append((depth, spent))
        if tree:
            mapping = {tuple(path): m for path, m in tree}
            if len(mapping) != len(tree) or () not in mapping:
                raise ValueError("invalid attack tree")
            return Proof(v, depth, mapping)
    return None


def start(v, old, *, precise=True, usage=None):
    check(v)
    if old not in v.actions:
        raise ValueError("illegal proposed move")
    if not any(j < 15 for _, j in v.actions):
        return None
    ranks = masks(v)
    # With only mines and a flag left, the original move already wins.
    if not any(bits & MOBILE for bits in ranks):
        return None
    flags = [i for i in (1, 3) if ranks[i] & (1 << 12)]
    if len(flags) == 1:
        if old[1] == flags[0]:
            return None
    elif not any(j in flags for _, j in v.actions):
        # Initiate a two-HQ proof only when we can test an HQ already.
        return None
    budgets = (
        BUDGETS
        if len(flags) == 1 and sum(bool(x) for x in ranks) <= 12
        else BUDGETS[:-1]
    )
    return search(v, old, ranks, precise=precise, budgets=budgets, usage=usage)


class Player:
    """One new player per match. The opaque base state is preserved until a proof."""

    def __init__(self, base, *, precise=True):
        self.base = base
        self.actor = base.actor
        self.precise = precise
        self.proof = None

    def step(self, own, side, first, events, state=None):
        v = reconstruct(own, side, first, events)
        if isinstance(state, Proof):
            return rotate(state.move(v), side), state
        m, post = self.base.step(own, side, first, events, state)
        plan = start(v, rotate(m, side), precise=self.precise)
        if plan is None:
            return m, post
        self.proof = plan
        return rotate(plan.move(v), side), plan
