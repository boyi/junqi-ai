"""Independent referee for the two conditional routes at the 1256th gate."""

from collections import Counter
from itertools import product

from junqi._engine import Game

from junqi.challenge114 import ROOT
from junqi.envs.game import rotate
from junqi.search.evidence import Evidence
from junqi.search.sampling import match, opening, supported
from junqi.search.tree import Simulation
from scripts.breakthrough_audit import cases


def positions(v):
    # One match per compatible joint assignment of B3, B5 and K5 with a
    # mine on B2. The verifier only needs the resulting board, not a policy.
    ev = Evidence(v.history)
    known = supported(ev)
    if 11 not in known[6]:
        raise ValueError("B2 cannot be a mine")
    for ranks in product(*(sorted(known[i]) for i in (7, 9, 54))):
        options = {**ev.options, ev.at[6]: (11,)}
        for cell, rank in zip((7, 9, 54), ranks, strict=True):
            options[ev.at[cell]] = (rank,)
        try:
            army = match(options, sorted(options, key=lambda t: len(options[t])))
        except ValueError:
            continue
        initial = opening(v)
        for i, r in army.items():
            initial[i] = -r
        sim = Simulation(initial, v.history)
        if sim.game.is_terminal() or sim.decision() != v:
            raise ValueError("incompatible completion")
        yield ranks, sim.game.get_global_state()[0]


def check(ranks, board, side):
    if side:
        board = [-r for r in reversed(board)]
    tally = Counter()

    def step(b, turn, move):
        game = Game.position(b, turn ^ side)
        action = rotate(move, side)
        if action not in game.get_legal_actions():
            raise ValueError("illegal continuation")
        game.step(action)
        return game

    def verify(game, winner):
        if not game.is_terminal() or game.get_rewards()[winner ^ side] != 1:
            raise ValueError("conditional result contradicted")

    def raid(game, k):
        # Fixed public counterattack. Enumerate all possible home replies.
        if game.is_terminal() or k == 3:
            verify(game, 1)
            return 1
        b = game.get_global_state()[0]
        attack = step(b, 1, ((54, 52), (52, 51), (51, 56))[k])
        if attack.is_terminal() or k == 2:
            verify(attack, 1)
            return 1
        child = attack.get_global_state()[0]
        return sum(
            raid(step(child, 0, rotate(m, side)), k + 1)
            for m in attack.get_legal_actions()
        )

    def capture(game, covered=False):
        # Take the flag directly unless B2 was cleared. Only the public
        # destination of the reply determines whether to send the officer.
        if game.is_terminal():
            verify(game, 0)
            return 1
        b = game.get_global_state()[0]
        count = 0
        for raw in game.get_legal_actions():
            reply = rotate(raw, side)
            after = step(b, 1, reply)
            if after.is_terminal():
                verify(after, 0)
                count += 1
                continue
            child = after.get_global_state()[0]
            if not covered and reply[1] == 6:
                count += capture(step(child, 0, (11, 6)), True)
            else:
                verify(step(child, 0, (6, 1)), 0)
                count += 1
        return count

    if all(r < 7 or r == 11 for r in ranks):
        tally["win_cases"] = 1
        tally["winning_lines"] = capture(step(board, 0, (52, 6)))
    if 2 <= ranks[2] <= 9:
        tally["loss_cases"] = 1
        tally["losing_lines"] = raid(step(board, 0, (11, 6)), 0)
    return tally


def audit():
    v, _ = list(cases(ROOT / "tests/engineer_views.json"))[3]
    if v.quiet + 6 >= 70:
        raise ValueError("quiet deadline too close")
    counts = Counter()
    for ranks, board in positions(v):
        tally = check(ranks, board, 0)
        if tally != check(ranks, board, 1):
            raise ValueError("rotation changed results")
        counts["assignments"] += 1
        counts.update(tally)
    return counts


if __name__ == "__main__":
    print(audit())
