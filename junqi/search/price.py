"""Value of the position after a quiet move, using only one player's view."""

from functools import lru_cache
from math import fsum

import torch

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.models import price as model
from junqi.search import column, matched, paired_reserve
from junqi.search.evidence import Evidence, combat, regular_moves, turns
from junqi.search.paired_reply import check
from junqi.search.sampling import supported


@lru_cache(maxsize=4)
def distances(goal):
    # Minimum ordinary moves on an empty board. Never used to exclude a reply.
    result = [12] * 60
    result[goal] = 0
    for depth in range(1, 12):
        for i, n in enumerate(result):
            if n == 12 and any(result[j] == depth - 1 for j in regular_moves(i)):
                result[i] = depth
    return tuple(result)


def top_two(values):
    best = sorted(values, reverse=True)
    return tuple((best + [0, 0])[:2])


def strength(r):
    return 8 if r == 10 else 4 if r == 1 else r if r <= 9 else 0


@lru_cache(maxsize=4096)
def expected(ranks):
    return sum(map(strength, ranks)) / len(ranks)


@lru_cache(maxsize=16384)
def clash(attacker, defender):
    # Uniform within each supported set is a feature, not a certainty.
    gain = survive = remove = 0
    for r in attacker:
        for s in defender:
            y = combat(r, s)
            survive += y == 1
            remove += y != 2
            gain += strength(s) * (y != 2) - strength(r) * (y != 1)
    n = len(attacker) * len(defender)
    return survive / n, remove / n, gain / n


def army(board, ranks, side, goals, own, occupied, last):
    """Material, routes, profitable contacts and the second-best line of attack."""
    target = [min(distances(k)[i] for k in goals) for i in range(60)]
    base = [min(distances(k)[i] for k in own) for i in range(60)]
    team = {i: rs for i, rs in ranks.items() if (board[i] < 0) == bool(side)}
    active = {
        i: expected(rs) for i, rs in team.items() if min(rs) <= 10 and i not in BASES
    }
    forward = [i for i in active if (i >= 30) == bool(side)]
    gates = [i for i in team if base[i] == 1]
    row = [
        len(team),
        len(active),
        sum(active.values()),
        *top_two(active.values()),
        sum(1 / len(rs) for rs in team.values() if 10 in rs),
        sum(1 / len(rs) for rs in team.values() if 1 in rs),
        len(forward),
        sum(active[i] for i in forward),
        sum(i in CAMPS for i in active),
        len(gates),
        sum(11 in team[i] for i in gates),
        sum(10 in team[i] for i in gates),
        *top_two(active[i] for i in active if base[i] <= 2),
        *top_two(active[i] for i in active if target[i] <= 2),
        *top_two(active[i] / max(1, target[i]) for i in active),
    ]
    attacks, routes, cover, access = {}, {}, {}, {}
    reachable, mobile = set(), set()
    count = near = enter = wins = tied = 0
    for i, j in moves(board, side):
        rs = frozenset(r for r in ranks[i] if r <= 10)
        if side and turns(i, j, occupied):
            rs = rs & {1}
        if not rs:
            raise ValueError("incompatible move")
        mass = len(rs) / len(ranks[i])
        count += mass
        reachable.add(j)
        mobile.add(i)
        survive = 1
        if board[j]:
            if 12 in ranks[j]:
                enter += mass / len(ranks[j])
            survive, remove, gain = clash(rs, ranks[j])
            wins += mass * survive
            tied += mass * (remove - survive)
            attacks[j] = max(attacks.get(j, 0), mass * gain)
        force = expected(rs) * mass * survive
        if target[j] <= 2:
            near += mass * survive
        routes[i] = max(routes.get(i, 0), force / max(1, target[j]))
        if target[j] <= 1:
            access[i] = max(access.get(i, 0), force)
        if base[j] == 1:
            cover[i] = max(cover.get(i, 0), force)
    row.extend(
        [
            count,
            len(reachable),
            len(mobile),
            near,
            enter,
            wins,
            tied,
            sum(1 for x in attacks.values() if x > 0),
            *top_two(attacks.values()),
            *top_two(routes.values()),
            *top_two(access.values()),
            *top_two(cover.values()),
            routes.get(last, 0),
            cover.get(last, 0),
            attacks.get(last, 0),
        ]
    )
    return row


def features(v, action):
    check(v)
    i, j = action
    if action not in v.actions or v.board[j]:
        raise ValueError("expected legal quiet move")
    if not v.history:
        raise ValueError("expected a public history")
    b = list(v.board)
    b[j], b[i] = b[i], 0
    return afterstate(b, v.history, v.quiet + 1, v.history[-1][2], len(v.history))


def afterstate(board, history, quiet, last, ply):
    if any(x < 0 and x not in (-12, -13) for x in board):
        raise ValueError("unmasked position")
    b = list(board)
    known = supported(Evidence(history))
    if known.keys() != {k for k, x in enumerate(b) if x < 0}:
        raise ValueError("inconsistent visible board")
    our = (b.index(12),)
    theirs = tuple(x for x in (1, 3) if 12 in known.get(x, ()))
    # Use the union of movement rights, then restrict railway turns per action.
    for k, rs in known.items():
        b[k] = -min(rs)
    ranks = {k: frozenset([x]) for k, x in enumerate(b) if x > 0} | known
    cells = set(ranks)
    rows = [
        army(b, ranks, 0, theirs, our, cells, last),
        army(b, ranks, 1, our, theirs, cells, last),
    ]
    return tuple(rows[0] + rows[1] + [len(theirs), ply, quiet])


def contrast(v, old, new):
    """Only the two visible afterstates enter the value and difference models."""
    return features(v, old), features(v, new)


MODES = (*model.MODES, "reply", "confirmed")


@torch.no_grad()
def roll(net, base, v, old, new, *, seed=15802):
    """Play two more turns each in paired worlds. Only the moving seat's
    private view determines its choices, even on a world where a flag is known.
    """
    check(v)
    worlds = paired_reserve.sample(base.actor, base.base.nets, v, count=12, seed=seed)
    step = paired_reserve.policy(base.actor)
    scores = []
    for sim in matched.starts(v, old, new, worlds):
        for ply in range(1, 5):
            if sim.game.is_terminal():
                break
            u = sim.decision()
            m, _ = step(u, ply, 0, False, False)
            sim.move(m)
        if sim.game.is_terminal():
            scores.append((sim.game.get_rewards()[0] + 1) / 2)
        else:
            if sim.game.current_player() != 1:
                raise ValueError("expected opponent to reply")
            b, _, q = sim.game.get_observation(0)
            h = sim.history
            x = afterstate(b, h, q, h[-2][2], len(h) - 1)
            z = net.standard(torch.tensor([x], dtype=torch.float32))
            scores.append(net.estimate(z).item())
    if len(scores) != 24:
        raise ValueError("missing continuation")
    return tuple(b - a for a, b in zip(scores[::2], scores[1::2], strict=True))


def predict(net, base, v, old, new):
    values = net.votes(contrast(v, old, new))
    trials = roll(net, base, v, old, new)
    return (*values, fsum(trials) / len(trials))


def choose(scores, mode):
    if mode == "reply":
        return scores[3] > model.MARGIN
    if mode == "confirmed":
        return min(scores[2], scores[3]) > model.MARGIN
    return model.accepts(scores[:3], mode)


class Player(column.Player):
    """A rejection consumes the first (and only) possible intervention, too."""

    def __init__(self, base, net, mode="adjusted"):
        if mode not in MODES:
            raise ValueError("unknown price mode")
        super().__init__(base, "wide", follow=False)
        self.net = net
        self.mode = mode

    def decide(self, v, old, choice):
        new, _ = super().decide(v, old, choice)
        scores = predict(self.net, self.base, v, old, new)
        return self.select(v, old, new, scores), None

    def select(self, v, old, new, scores):
        return new if choose(scores, self.mode) else old
