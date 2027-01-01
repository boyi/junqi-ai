"""Confirm a rescue after both continuations have had time to answer a fight."""

from dataclasses import dataclass
from functools import lru_cache
from math import fsum

import torch

from junqi.search import quiet_tempo as tempo
from junqi.search import quiet_value as search
from junqi.search.paired_reply import check

paired = search.paired
value = search.value
MINIMUM = 6
LIMIT = 12


def settled(ply, paths):
    """Even reply depth. Each path supplies public combat and a terminal marker."""
    if ply >= LIMIT or all(done for _, done in paths):
        return True
    if ply < MINIMUM or not any(any(events) for events, _ in paths):
        return False
    return all(done or not any(events[-2:]) for events, done in paths)


@dataclass(frozen=True)
class Verdict:
    reason: str
    previous: bool = False
    accept: bool = False
    hits: int = 0
    short: float | None = None
    extended: float | None = None
    depths: tuple = ()


def gain(models, rows):
    """Compare masked values. A finished line contributes its adjudicated score."""
    if len(rows) != paired.COUNT or any(len(row) != 2 for row in rows):
        raise ValueError("incomplete continuation")
    table = {0.0: 0.0, 0.5: 0.5, 1.0: 1.0}
    queries = list(
        dict.fromkeys(x for pair in rows for x in pair if isinstance(x, tuple))
    )
    if queries:
        for x, (_, draw, win) in zip(
            queries, value.predict(models, queries).tolist(), strict=True
        ):
            table[x] = win + 0.5 * draw
    return fsum(table[y] - table[x] for x, y in rows) / len(rows)


class Line:
    def __init__(self, board, v, q, rescue):
        self.sim = search.Simulation(board, v.history)
        if (
            self.sim.game.is_terminal()
            or self.sim.game.current_player()
            or self.sim.decision() != v
        ):
            raise ValueError("inconsistent root")
        self.rescue = rescue
        self.extra = q.extra
        self.sim.move(q.move if rescue else q.old)
        self.combat = []

    def advance(self, step, depth):
        if self.sim.game.is_terminal():
            return
        move, self.extra = step(
            self.sim.decision(), depth, LIMIT, self.rescue, self.extra
        )
        self.sim.move(move)
        self.combat.append(bool(self.sim.prefix[-1][3]))

    def status(self):
        return self.combat, self.sim.game.is_terminal()


def compare(step, board, v, q, previous, encode, audit=None):
    lines = [Line(board, v, q, a) for a in (False, True)]
    for depth in range(1, LIMIT + 1):
        for a, line in enumerate(lines):
            line.advance(step, depth)
            if depth == 2 and line.sim.prefix != previous[a]:
                raise ValueError("changed initial reply")
        if depth % 2 == 0 and settled(depth, [x.status() for x in lines]):
            break
    leaves = tuple(search.leaf(x.sim, encode) for x in lines)
    if audit:
        audit(step, board, depth, tuple(x.sim.prefix for x in lines), leaves)
    return leaves, depth


@torch.no_grad()
def evaluate(
    actor, nets, models, v, q, seed=search.SEED, *, audit=None, backwards=False
):
    check(v)
    if q.move == q.old:
        raise ValueError("identical moves")
    before, after = tempo.routes(v, q)
    if before < after:
        return Verdict("race")

    tree = search.explore(
        actor,
        nets,
        v,
        q,
        seed,
        audit=audit.short if audit else None,
        backwards=backwards,
        depth=2,
    )
    count = paired.COUNT
    paths = tree[1]
    hits = sum(
        len(line) > 1 and tempo.capture(line[1], q.old[1])
        for (i, a), (line, _) in paths.items()
        if not a
    )
    urgent = hits * 2 >= count
    short = None
    if not urgent:
        short = search.gain(search.probabilities(models, tree)["two"])
        if short <= value.MARGIN:
            return Verdict("retain", hits=hits, short=short)

    boards = paired.sample(actor, nets, v, seed=seed)
    if len(boards) != count:
        raise ValueError("missing paired worlds")
    step = paired.policy(actor)
    encode = lru_cache(maxsize=count * 2)(value.vector)
    rows = []
    depths = []
    for i in reversed(range(count)) if backwards else range(count):
        prev = (paths[i, 0][0], paths[i, 1][0])
        if urgent:
            # Keep 151's terminal fallback for likely losses on the next reply.
            scores = []
            for a in (0, 1):
                result, line = paired.play(step, v, q, boards[i], search.DEPTH, bool(a))
                if prev[a] != line[:3]:
                    raise ValueError("terminal path changed initial reply")
                if audit:
                    audit.terminal(step, boards[i], search.DEPTH, bool(a), result, line)
                scores.append(result.score)
            rows.append(tuple(scores))
        else:
            pair, depth = compare(step, boards[i], v, q, prev, encode, audit)
            rows.append(pair)
            depths.append(depth)
    if backwards:
        rows.reverse()
        depths.reverse()
    extended = gain(models, rows)
    better = extended > value.MARGIN
    return Verdict(
        "contact" if urgent else "extend",
        better if urgent else True,
        better,
        hits,
        short,
        extended,
        tuple(depths),
    )


@dataclass
class Gate:
    nets: object
    models: list
    seed: int = search.SEED

    def __call__(self, actor, v, q):
        return evaluate(actor, self.nets, self.models, v, q, self.seed).accept


@torch.no_grad()
def direct(models, v, q):
    # Score the two public afterstates before any random response is selected.
    inputs = [value.direct(v, m) for m in (q.old, q.move)]
    return search.gain(value.predict(models, inputs).tolist())


def confirmed(reason, selected, initial):
    """The emergency policy already compares outcomes to termination."""
    return selected and (reason == "contact" or initial > 0)


@dataclass
class Confirmed(Gate):
    def __call__(self, actor, v, q):
        initial = direct(self.models, v, q)
        result = evaluate(actor, self.nets, self.models, v, q, self.seed)
        return confirmed(result.reason, result.accept, initial)
