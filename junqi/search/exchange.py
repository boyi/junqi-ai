"""Short material exchanges at the destination of a proposed root move."""

from math import exp, isfinite

from junqi._engine import moves
from junqi.envs.game import BASES, CAMPS
from junqi.search.balanced import sample
from junqi.search.endgame import captures, mobile
from junqi.search.evidence import combat


def values(material):
    if len(material) != 11 or any(not isfinite(v) or not 0 < v <= 4 for v in material):
        raise ValueError("expected 11 positive material estimates")
    return (0.0, *material)


def trade(rank, target, cost):
    if not target:
        return 0.0
    result = combat(rank, target)
    return (cost[target] if result != 2 else 0.0) - (cost[rank] if result != 1 else 0.0)


def recovery(board, origin, dst, attackers, cost):
    # The reply origin and a surviving enemy are public. Choose *one* of
    # our responses for this observation, including declining the exchange.
    after = board.copy()
    after[origin], after[dst] = 0, -13
    ranks = {after[i] for i, j in moves(after, 0) if j == dst}
    if not ranks:
        return [0.0] * len(attackers)
    options = [[0.0] * len(attackers)]
    for rank in sorted(ranks):
        options.append([trade(rank, t, cost) for t in attackers])
    return max(options, key=sum)


def exchange(board, guard, worlds, move, cost):
    """Mean gain when the opponent can choose a profitable local reply.

    The opponent is conservatively allowed to know the moved rank. This
    heuristic never certifies an outcome or rules out any legal move.
    """
    i, j = move
    rank = board[i]
    gains = [trade(rank, -w[j], cost) for w in worlds]
    live = [k for k, w in enumerate(worlds) if not w[j] or combat(rank, -w[j]) == 1]
    if not live or j in CAMPS:
        return sum(gains) / len(gains)
    after = guard.possible.copy()
    after[i], after[j] = 0, rank
    risk = [0.0] * len(worlds)
    for x, takers in captures(after, j, guard, moves(after, 1)):
        survivors = []
        for k in live:
            r = -worlds[k][x]
            if r not in takers:
                continue
            if combat(r, rank) == 3:
                risk[k] = max(risk[k], cost[rank] - cost[r])
            else:
                survivors.append(k)
        if survivors:
            recover = recovery(after, x, j, [-worlds[k][x] for k in survivors], cost)
            for k, value in zip(survivors, recover, strict=True):
                risk[k] = max(risk[k], cost[rank] - value)
    return (sum(gains) - sum(risk)) / len(worlds)


def adjust(ranked, cost, strength, v, evidence, pred, guard, counter=0.0, mobility=None):
    if (
        guard.forced
        or guard.danger
        or v.quiet >= 24
        or min(mobile(v.board, 0), mobile(guard.possible, 1)) <= 2
    ):
        return
    actions = [
        m for m in ranked if m[1] not in BASES and (counter or m[1] not in CAMPS)
    ]
    if not actions:
        return
    worlds = list(sample(v, evidence, pred, tag="exchange", count=16))
    if counter:
        from junqi._engine import counterattacks

        scores = counterattacks(v.board, worlds, actions, cost)
        if mobility is not None:
            from junqi.search.mobility import adjust as mobilize

            mobilize(ranked, v.board, worlds, actions, mobility)
        for m, (gain, local, full) in zip(actions, scores, strict=True):
            # One opponent turn: a capture elsewhere can replace a recapture,
            # but charging for both would systematically punish initiative.
            penalty = (1 - counter) * min(0.0, gain - local) + counter * min(
                0.0, gain - full
            )
            ranked[m] *= exp(strength * penalty)
        return
    for m in actions:
        gain = exchange(v.board, guard, worlds, m, cost)
        ranked[m] *= exp(strength * min(0.0, gain))
