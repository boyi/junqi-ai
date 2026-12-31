"""Referee cross-check for the two entrances to A4 on the third public prefix."""

from collections import Counter
from itertools import product

from junqi._engine import Game

from junqi.envs.game import rotate
from junqi.search.evidence import Evidence
from junqi.search.sampling import match, opening, supported
from junqi.search.tree import Simulation
from scripts.last_contact_audit import FIXTURES, cases

ATTACK = (9, 4)
REPLY = ((46, 52), (52, 57), (57, 56))


def pairs(v):
    """One compatible complete opening per feasible A5/B4 identity pair."""
    ev = Evidence(v.history)
    known = supported(ev)
    for a, b in product(sorted(known[4]), sorted(known[8])):
        options = {**ev.options, ev.at[4]: (a,), ev.at[8]: (b,)}
        try:
            army = match(options, sorted(options, key=lambda i: len(options[i])))
        except ValueError:
            continue
        initial = opening(v)
        for i, rank in army.items():
            initial[i] = -rank
        sim = Simulation(initial, v.history)
        if sim.game.is_terminal() or sim.decision() != v:
            raise ValueError("incompatible public prefix")
        yield a, b, initial, sim.game.get_global_state()[0]


def check(board, side, weak, blocked):
    """Check fixed public lines and enumerate every reply of the other player."""
    if side:
        board = [-r for r in reversed(board)]
    stats = Counter()

    def step(b, turn, m):
        game = Game.position(b, turn ^ side)
        move = rotate(m, side)
        if move not in game.get_legal_actions():
            raise ValueError("route unavailable")
        game.step(move)
        return game

    def result(g, expected):
        if not g.is_terminal() or g.get_rewards()[side] != expected:
            raise ValueError("unexpected result")

    def counter(b, m, k):
        g = step(b, 0, m)
        if g.is_terminal():
            result(g, -1)
            return 1
        g = step(g.get_global_state()[0], 1, REPLY[k])
        if g.is_terminal() or k == 2:
            result(g, -1)
            return 1
        child = g.get_global_state()[0]
        return sum(
            counter(child, rotate(r, side), k + 1) for r in g.get_legal_actions()
        )

    if weak:
        g = step(board, 0, ATTACK)
        if g.is_terminal():
            raise ValueError("unexpected immediate win")
        after = g.get_global_state()[0]
        for reply in g.get_legal_actions():
            h = step(after, 1, rotate(reply, side))
            if h.is_terminal():
                raise ValueError("opponent can finish")
            result(step(h.get_global_state()[0], 0, (4, 3)), 1)
            stats["winning_replies"] += 1
    if blocked:
        for action in Game.position(board, side).get_legal_actions():
            m = rotate(action, side)
            if m != ATTACK:
                stats["other_moves"] += 1
                stats["losses"] += counter(board, m, 0)
    return stats


def audit(v):
    if v.quiet + 6 >= 70:
        raise ValueError("quiet deadline too close")
    stats = Counter()
    for a, b, _, board in pairs(v):
        weak, blocked = a < 4, b >= 4
        counts = check(board, 0, weak, blocked)
        if counts != check(board, 1, weak, blocked):
            raise ValueError("rotation changed race")
        stats.update(counts)
        stats["pairs"] += 1
        stats["weak"] += int(weak)
        stats["blocked"] += int(blocked)
    return stats


if __name__ == "__main__":
    print(audit(list(cases(FIXTURES))[2][0]))
