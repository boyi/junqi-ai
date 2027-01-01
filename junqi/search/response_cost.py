"""Count actual replies by a frozen masked opponent on paired compatible openings."""

import torch

from junqi.envs.game import private_setup, rotate
from junqi.search import attack_cost, paired_reserve
from junqi.search.paired_reply import check
from junqi.search.tree import Simulation

DRAWS = 12
SEED = 16411


def removed(base, v, b, m):
    """Identity before our move of the piece lost in the enemy reply, if any."""
    check(v)
    sim = Simulation(b, v.history)
    if sim.game.is_terminal() or sim.game.current_player() or sim.decision() != v:
        raise ValueError("wrong observation")
    sim.move(m)
    if sim.game.is_terminal():
        return None
    # Only the sampled opponent's own ranks and the public prefix are visible.
    prefix = [(*e[:4], *e[5:]) for e in v.history] + [sim.prefix[0]]
    actual, _ = base.step(private_setup(b, 1), 1, v.history[0][0], prefix)
    sim.move(rotate(actual, 1))
    _, _, j, result, *_ = sim.prefix[1]
    return attack_cost.origin(j, m) if result in (1, 3) else None


def vulnerable(g, old, new):
    risk = attack_cost.at_stake(g, old)
    if not risk:
        return set()
    lost = attack_cost.contacts(g, old) - attack_cost.contacts(g, new)
    opened = attack_cost.counters(g, new) - attack_cost.counters(g, old)
    return {
        i for i, _ in lost if g.possible[i] > risk and any(j == i for _, j in opened)
    }


@torch.no_grad()
def counts(base, v, owners, a, b):
    """Compare the same set of threatened officers on both arms, including trades."""
    if (
        not owners
        or not v.history
        or a == b
        or any(m not in v.actions or v.board[m[1]] for m in (a, b))
    ):
        raise ValueError("need two different quiet moves and an exposed attacker")
    worlds = paired_reserve.sample(
        base.actor, base.base.nets, v, count=DRAWS, seed=SEED
    )
    if len(worlds) != DRAWS:
        raise ValueError("missing samples")
    return tuple(
        sum(removed(base, v, army, m) in owners for army in worlds) for m in (a, b)
    )


class Player(attack_cost.Player):
    """On direct threats, require evidence that the reply would actually remove us."""

    def choose(self, v, g, old, ranked):
        choice = attack_cost.select(v, g, old, ranked)
        top = ranked[0]
        if choice == top:
            return top
        owners = vulnerable(g, old, top)
        if owners:
            before, after = counts(self.base, v, owners, top, choice or old)
            if before <= after:
                return top
        return choice
