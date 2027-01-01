"""At a projected pursuit, check which exit the frozen player would actually use."""

from functools import lru_cache

from junqi._engine import moves
from junqi.envs.game import reconstruct
from junqi.search import attack_cost, cover_cost, pursuit, pursuit_trap
from junqi.search.clean_capture import conceded
from junqi.search.evidence import Evidence, combat
from junqi.search.guard import Guard, after
from junqi.search.sampling import opening


def follow(base, v, a, reply):
    """A pair of hypothetical quiet moves, with no opponent identities in the prefix."""
    own = opening(v)
    h = [(*e[:4], *e[5:]) for e in v.history] + [
        (0, *a, 0, -1, -1),
        (1, *reply, 0, -1, -1),
    ]
    f = h[0][0]
    u = reconstruct(own, 0, f, h)
    if not u.actions:
        return False
    # One fixed continuation policy. Never recursively invoke this procedure.
    move, _ = pursuit_trap.Combined(base).step(own, 0, f, h)
    g = Guard(u, Evidence(u.history))
    i, j = move
    if not u.board[j]:
        return not conceded(g, move)
    return all(combat(u.board[i], r) != 2 for r in g.known[j])


def allows(g, a, forcing):
    b = after(g.possible, *a)
    return {m for m in moves(b, 1) if not b[m[1]] and m in forcing}


def plan(base, v, g, old, ranked):
    forcing = pursuit_trap.traps(g, old)
    best = cover_cost.cover(v, g, old, ranked) or old

    @lru_cache(None)
    def viable(a):
        return all(follow(base, v, a, e) for e in sorted(allows(g, a, forcing)))

    if viable(best):
        return None if best == old else best
    safe = {ranked[0]}
    if len(ranked) > 1:
        safe.update(pursuit.screen(v, ranked[0], ranked[1:]))
    for a in ranked:
        if a in safe and viable(a):
            return a
    return None if best == old else best


class Player(cover_cost.Player):
    def choose(self, v, g, old, ranked):
        if attack_cost.at_stake(g, old):
            return super().choose(v, g, old, ranked)
        return plan(self.base, v, g, old, ranked)
