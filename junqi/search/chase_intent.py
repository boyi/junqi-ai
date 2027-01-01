"""Predict whether a possible forcing chase will be used immediately."""

from math import fsum

import torch

from junqi.envs.game import private_setup, rotate
from junqi.models import aftermath as model
from junqi.search import (
    aftermath,
    attack_cost,
    exit_cost,
    paired_reserve,
    pursuit,
    pursuit_trap,
)
from junqi.search.paired_reply import check
from junqi.search.tree import Simulation

DRAWS = 12
SEED = 16501


def reply(base, v, board, move):
    """Run one masked opposing turn in a compatible world without a pending plan."""
    check(v)
    sim = Simulation(board, v.history)
    if sim.game.is_terminal() or sim.game.current_player() or sim.decision() != v:
        raise ValueError("different observation")
    sim.move(move)
    if sim.prefix[0][3]:
        raise ValueError("expected quiet move")
    if sim.game.is_terminal():
        return None
    # A View's fifth field is the observer's private rank. Never pass it across.
    public = [(*e[:4], *e[5:]) for e in v.history] + [sim.prefix[0]]
    m, _ = base.step(private_setup(board, 1), 1, v.history[0][0], public)
    sim.move(rotate(m, 1))
    e = sim.prefix[1]
    return tuple(e[1:3]) if not e[3] else None


@torch.no_grad()
def votes(base, v, move, forcing, *, seed=SEED):
    check(v)
    if not forcing or not v.history or move not in v.actions or v.board[move[1]]:
        raise ValueError("expected a quiet move and at least one chase")
    samples = paired_reserve.sample(
        base.actor, base.base.nets, v, seed=seed, count=DRAWS
    )
    if len(samples) != DRAWS:
        raise ValueError("incomplete draws")
    return sum(reply(base, v, board, move) in forcing for board in samples)


def probability(actor, nets, v, move, forcing):
    """Probability mass assigned by the frozen 161 reply ensemble."""
    x = aftermath.encode(actor, v, move)
    p = model.estimate(nets, x)["prob"]
    return fsum(prob for a, prob in zip(x.actions, p, strict=True) if a in forcing)


def can_wait(v, move, defence):
    return bool(defence and move in pursuit.screen(v, defence, [move]))


class Direct(attack_cost.Player):
    """Ablation. Keep only the response to an immediate proven capture."""

    def choose(self, v, g, old, ranked):
        if attack_cost.at_stake(g, old):
            return attack_cost.select(v, g, old, ranked)
        return None


class Hold(attack_cost.Player):
    """Decline advance prevention when returning to the original move passes defence."""

    def choose(self, v, g, old, ranked):
        best = attack_cost.select(v, g, old, ranked)
        if not best or attack_cost.at_stake(g, old) or not can_wait(v, old, best):
            return best
        if self.anticipate(v, old, pursuit_trap.traps(g, old)):
            return best
        return None

    def anticipate(self, v, old, forcing):
        return False


class Player(Hold):
    def anticipate(self, v, old, forcing):
        return bool(votes(self.base, v, old, forcing))


class Half(Hold):
    def anticipate(self, v, old, forcing):
        return votes(self.base, v, old, forcing) * 2 >= DRAWS


WINDOW = 8
REPLICAS = 3
REQUIRED = 2


def agreements(base, v, *, stop=WINDOW, seed=SEED, quorum=1):
    """Can the model explain recent public moves under currently plausible armies?

    This is a retrospective check at the current decision. Samples condition on
    the whole observed prefix. The opponent sees only its own sampled ranks and
    the public events before each action, starting each probe without a plan.
    """
    check(v)
    if not 1 <= quorum <= REPLICAS:
        raise ValueError("invalid quorum")
    h = [(*e[:4], *e[5:]) for e in v.history]
    times = [i for i, e in enumerate(h) if e[0]][-WINDOW:]
    if not times:
        return 0
    samples = paired_reserve.sample(
        base.actor, base.base.nets, v, seed=seed, count=REPLICAS
    )
    if len(samples) != REPLICAS:
        raise ValueError("incomplete draws")
    opposing = []
    for board in samples:
        sim = Simulation(board, v.history)
        if sim.game.is_terminal() or sim.game.current_player() or sim.decision() != v:
            raise ValueError("different observation")
        opposing.append(private_setup(board, 1))
    hits = 0
    for i in reversed(times):
        matches = 0
        for j, own in enumerate(opposing, 1):
            chosen, _ = base.step(own, 1, h[0][0], h[:i])
            matches += chosen == h[i][1:3]
            if matches >= quorum:
                hits += 1
                break
            if matches + len(opposing) - j < quorum:
                break
        if hits >= stop:
            break
    return hits


class Adaptive(Player):
    """Require evidence the rival resembles 140 before trusting negative votes."""

    quorum = 1

    def choose(self, v, g, old, ranked):
        if (
            not attack_cost.at_stake(g, old)
            and agreements(self.base, v, stop=REQUIRED, quorum=self.quorum) < REQUIRED
        ):
            return exit_cost.plan(self.base, v, g, old, ranked)
        return super().choose(v, g, old, ranked)


class Majority(Adaptive):
    """At least two sampled armies must agree on each matched prior move."""

    quorum = 2
