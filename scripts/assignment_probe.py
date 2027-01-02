"""Count alternatives to active bomb attacks. No claims about their outcomes."""

import argparse
from collections import Counter
from pathlib import Path

from junqi._engine import Game, moves

from junqi.envs.game import BASES, CAMPS, Memory, private_setup, rotate
from junqi.search.evidence import Evidence, combat
from junqi.search.paired_reply import check
from junqi.search.sampling import supported
from scripts import assignment_trial as trial
from scripts import reexposure_games as games


def escapes(board, camp, j, ranks):
    """Can this target capture, survive and leave the bomb's range in one move?"""
    best = max((r for r in ranks if r <= 9), default=0)
    if best <= 1:
        return False
    b = list(board)
    b[j] = -best
    for src, y in moves(b, 1):
        if src == j and 1 <= b[y] < best:
            after = b.copy()
            after[j], after[y] = 0, -best
            if (camp, y) not in moves(after, 0):
                return True
    return False


def options(v, m):
    check(v)
    i, j = m
    if m not in v.actions or v.board[i] != 10 or v.board[j] != -13 or j in BASES:
        raise ValueError("not an eligible attack")
    other = [v.board[a] for a, z in v.actions if z == j and a != i and v.board[a] != 10]
    both = any(a != i and z == j and v.board[a] == 10 for a, z in v.actions)
    camps = [z for a, z in v.actions if a == i and z in CAMPS and not v.board[z]]
    ranks = supported(Evidence(v.history))[j]
    hold = protected = False
    for camp in camps:
        b = list(v.board)
        b[i], b[camp] = 0, 10
        if (camp, j) in moves(b, 0):
            hold = True
            if not escapes(b, camp, j, ranks):
                protected = True
    return other, {
        "attacks": True,
        "both": both,
        "other": bool(other),
        "camp": bool(camps),
        "hold": hold,
        "no_exit": protected,
    }


def scan(b, f, h, side=None):
    memories = [Memory(private_setup(b, s), s, f) for s in (0, 1)]
    game = Game(b, f)
    for k, e in enumerate(h):
        s, i, j, *_ = e
        mem = memories[s]
        if (
            (s == side or side is None)
            and k < 40
            and mem.board[i] == 10
            and mem.board[j] == -13
            and j not in BASES
        ):
            others, counts = options(mem.decision(), rotate((i, j), s))
            # The referee labels a fixed opportunity only after the screen.
            rank = abs(game.get_global_state()[0][j])
            counts["win_now"] = any(combat(a, rank) == 1 for a in others)
            yield rank <= 6, counts
        if game.step((i, j)) != e:
            raise ValueError("incorrect event")
        for memory in memories:
            memory.push(e)
    if not game.is_terminal():
        raise ValueError("truncated record")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=trial.SPLITS)
    p.add_argument("paths", type=Path, nargs="+")
    a = p.parse_args()
    totals = {True: Counter(), False: Counter()}
    for name, path in zip(trial.SPLITS[a.split], a.paths, strict=True):
        for g in games.stream(path):
            if name != g["group"]:
                raise ValueError("wrong cohort")
            for small, counts in scan(g["board"], g["first"], g["events"]):
                totals[small].update(counts)
    print(totals)
