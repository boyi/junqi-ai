"""112C. Solve small public endgames through the no-combat deadline.

Use a shared quiet-move graph only when its legal actions and terminal
utilities agree for every supported rank. Abstain on unsupported battles.
"""

from functools import lru_cache

from junqi._engine import Game, moves
from junqi.agents.inference import probabilities
from junqi.envs.game import BASES, reconstruct, rotate
from junqi.models.policy import load_actor
from junqi.search import approach, intruder
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


class Unsupported(Exception):
    pass


def contact(game, side):
    """A nonterminal battle is supported only with a forced win next ply.

    After an enemy sacrifice every legal reply must win. In the reverse
    direction a single winning enemy reply suffices (they know their rank).
    """
    for a in game.get_legal_actions():
        nxt = Game.position(game.get_global_state()[0], 1 - side)
        nxt.step(a)
        win = nxt.is_terminal() and nxt.get_rewards()[1 - side] == 1
        if side == 1 and not win:
            raise Unsupported
        if side == 0 and win:
            return -1
    if side == 0:
        raise Unsupported
    return 1


def transitions(board, side):
    game = Game.position(board, side)
    if game.is_terminal():
        raise Unsupported
    result = {}
    for a in game.get_legal_actions():
        g = Game.position(board, side)
        e = g.step(a)
        if g.is_terminal():
            result[a] = int(g.get_rewards()[0])
        elif e[3]:
            result[a] = contact(g, side)
        else:
            result[a] = None
    return result


class Table:
    def __init__(self, fixed, own, ranks):
        self.fixed = fixed
        self.own = own
        self.ranks = ranks
        self.edges = {}
        self.values = {}

    def graph(self, i, j, side):
        key = (i, j, side)
        if key not in self.edges:
            board = list(self.fixed)
            board[i] = self.own
            common = None
            for rank in self.ranks:
                board[j] = -rank
                edges = transitions(board, side)
                if common is not None and edges != common:
                    raise Unsupported
                common = edges
            self.edges[key] = common
        return self.edges[key]

    def options(self, i, j, side, left):
        # The engine has already tested blockade before the quiet clock.
        for a, result in self.graph(i, j, side).items():
            if result is None:
                if left == 1:
                    result = 0
                else:
                    x, y = (i, a[1]) if side else (a[1], j)
                    result = self.value(x, y, 1 - side, left - 1)
            yield a, result

    def value(self, i, j, side, left):
        key = (i, j, side, left)
        if key not in self.values:
            pick = min if side else max
            self.values[key] = pick(r for _, r in self.options(i, j, side, left))
        return self.values[key]


@lru_cache(maxsize=1)
def table(fixed, own, ranks):
    return Table(fixed, own, ranks)


def scores(v):
    check(v)
    if not 0 <= v.quiet < 70:
        raise ValueError("invalid quiet clock")
    if not v.actions or sum(x < 0 for x in v.board) > 5:
        return None
    i = v.actions[0][0]
    if any(a != i for a, _ in v.actions):
        return None
    fixed = [max(0, x) for x in v.board]
    fixed[i] = 0
    # Other friendly pieces must stay locked even with both movers removed.
    if moves(fixed, 0):
        return None
    known = supported(Evidence(v.history))
    active = [x for x, r in known.items() if x not in BASES and min(r) <= 10]
    if len(active) != 1:
        return None
    j = active[0]
    ranks = tuple(sorted(known[j]))
    if max(ranks) > 10 or len(ranks) > 4 or (1 in ranks and len(ranks) > 1):
        return None
    for cell, rs in known.items():
        if cell != j:
            if len(rs) != 1:
                return None
            fixed[cell] = -next(iter(rs))
    solver = table(tuple(fixed), v.board[i], ranks)
    try:
        result = dict(solver.options(i, j, 0, 70 - v.quiet))
    except Unsupported:
        return None
    if set(result) != set(v.actions):
        raise ValueError("inconsistent quiet position")
    return result


def improve(actor, v, proposed):
    if proposed not in v.actions:
        raise ValueError("invalid proposal")
    values = scores(v)
    if not values or values[proposed] == max(values.values()):
        return proposed
    best = max(values.values())
    return intruder.select(actor, v, {a for a, x in values.items() if x == best})


def decide(actor, v, old, pending=None):
    q = approach.decide(actor, v, old, pending, balanced=True)
    m = improve(actor, v, q.move)
    return q if m == q.move else approach.Decision(m)


class QuietPlayer:
    def __init__(self, path):
        self.actor = load_actor(path)

    def step(self, own, side, first, events, pending=None):
        v = reconstruct(own, side, first, events)
        p = probabilities(self.actor, v)
        q = decide(self.actor, v, v.actions[p.index(max(p))], pending)
        return rotate(q.move, side), q.pending
