"""Score the actions only after a decision, with the referee isolated from the policy."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi import challenge191
from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search.root_choice import Player
from scripts.reexposure_audit import free, human


def risks(b, f, prefix, move, reply=None):
    """Referee-only. Include both pre-existing exposure and new exposure."""
    g = Game(b, f)
    for e in prefix:
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("bad transcript")
    if g.current_player() != 0:
        raise ValueError("expected own turn")
    rank = g.get_observation(0)[0][move[0]]
    event = g.step(move)
    c = Counter(lost=int(5 <= rank <= 8 and event[3] == 2))
    if g.is_terminal():
        if reply is not None:
            raise ValueError("reply after terminal")
        return c
    board = g.get_global_state()[0]
    legal = g.get_legal_actions()
    targets = free(board, legal)
    c["free"] += int(bool(targets))
    c["flag"] += int(any(board[j] == 12 for _, j in legal))
    if reply is not None:
        c["taken"] += int(tuple(reply[1:3]) in targets)
    return c


def observe(engine, b, f, h):
    """No continuation, no simulated human replies, no plan from a different player."""
    own = private_setup(b, 0)
    c = Counter(games=1)
    flipped = []
    for k, e in enumerate(h):
        if not e[0]:
            c["decisions"] += 1
            old, new, r = engine.compare(own, 0, f, h[:k])
            if r:
                c["reinforced" if r.reinforced else "direct"] += 1
                mirror = engine.compare(own[::-1], 1, 1 - f, flipped)
                if mirror[2] != r or any(
                    (tuple(59 - x for x in m), post) != alt
                    for (m, post), alt in zip((old, new), mirror[:2], strict=True)
                ):
                    raise ValueError("different shadow decision after seat swap")
                v = reconstruct(own, 0, f, h[:k])
                if old[0] not in v.actions or new[0] not in v.actions:
                    raise ValueError("bad decision")
                for name, m in (("old", old[0]), ("new", new[0])):
                    c.update(
                        {name + "_" + x: y for x, y in risks(b, f, h[:k], m).items()}
                    )
        flipped.append(reverse(e))
    return c


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    engine = Player(challenge191.load()[1].player)
    totals = Counter()
    for b, f, h in human(a.source):
        totals.update(observe(engine, b, f, h))
    print(json.dumps(totals, sort_keys=True))
