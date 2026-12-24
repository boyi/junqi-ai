"""Postgame counts. Never use revealed targets as policy inputs."""

from collections import Counter
from pathlib import Path
import sys
from junqi._engine import Game
from junqi.envs.game import Memory, private_setup, replay
from junqi.models.belief import possibilities
from junqi.training.storage import records


def audit(paths):
    c = Counter()
    for path in paths:
        for r in records(path):
            replay(r)
            b = r["initial"]
            c["games"] += 1
            c["both"] += int(b[31] == b[33] == 1)
            c["engineers"] += b[30:35].count(1)
            c["bombs"] += b[35:40].count(10)
            c["two_bombs"] += int(b[35:40].count(10) == 2)
            for i in range(30, 35):
                c[f"engineer{i}"] += int(b[i] == 1)
            game = Game(b, r["first"])
            mem = Memory(private_setup(b, 0), 0, r["first"])
            for ply, event in enumerate(r["events"]):
                p, i, j = event[:3]
                board = game.get_global_state()[0]
                if p == 0 and board[i] == 10:
                    c["bomb_moves"] += 1
                    if ply < 20:
                        c["early_moves"] += 1
                    if board[j] < 0:
                        c["attacks"] += 1
                        if ply < 20:
                            c["early"] += 1
                        target = -board[j]
                        if target <= 5:
                            c["small"] += 1
                            if ply < 20:
                                c["early_small"] += 1
                            ranks = possibilities(mem.history)[j]
                            if max(ranks) <= 5:
                                c["known_small"] += 1
                                if any(
                                    z == j and max(ranks) < board[x] < 10
                                    for x, z in mem.decision().actions
                                ):
                                    c["certain_alternative"] += 1
                        if target in (8, 9):
                            c["high"] += 1
                if p == 1 and board[j] == 10:
                    c["passive"] += 1
                game.step(tuple(event[1:3]))
                mem.push(event)
    return dict(c)


if __name__ == "__main__":
    print(audit(list(map(Path, sys.argv[1:]))))
