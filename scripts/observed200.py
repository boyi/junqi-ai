"""Retrospective only. Reconstruct AI decisions, then score immediate risks privately."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi import challenge191
from junqi.envs.game import private_setup
from junqi.models.axis_value import Score
from junqi.search import axis
from scripts.reexposure_audit import free, human


def decisions(base, weights, own, f, prefix):
    # No plan from a different player can be assumed on a historical prefix.
    moves = {}
    for name, select in (("left", axis.left), ("right", axis.right)):
        engine = axis.Player(base, select)
        m, _ = engine.step(own, 0, f, prefix)
        moves[name] = m
    native = "right" if own[58] == 12 else "left"
    choice = (
        native
        if not weights(own[30:], f)
        else ("left" if native == "right" else "right")
    )
    moves["native"] = moves[native]
    moves["learned"] = moves[choice]
    return moves


def risk(b, f, h, m):
    """Referee checks only. Never callable by a selector."""
    game = Game(b, f)
    for e in h:
        if game.step(tuple(e[1:3])) != e:
            raise ValueError("referee mismatch")
    event = game.step(m)
    if game.is_terminal():
        return event, set(), False
    board, side, _ = game.get_global_state()
    if side != 1:
        raise ValueError("expected opponent")
    legal = game.get_legal_actions()
    return event, free(board, legal), any(board[j] == 12 for _, j in legal)


def target_outcome(original, reply, alternative, event, attacks):
    # Follow the particular officer, even if either move changes its square.
    source = original[0] if original[1] == reply[1] else reply[1]
    cell = source
    if alternative[0] == source:
        if event[3] in (2, 3):
            return "lost" if event[3] == 2 else "trade"
        cell = alternative[1]
    return "still_free" if any(dst == cell for _, dst in attacks) else "spared"


@torch.no_grad()
def observe(b, f, h, base, weights):
    own = private_setup(b, 0)
    c = Counter(games=1)
    game = Game(b, f)
    for k, e in enumerate(h):
        m = tuple(e[1:3])
        if e[0] == 0:
            options = decisions(base, weights, own, f, h[:k])
            c["decisions"] += 1
            c["disagree"] += int(options["left"] != options["right"])
            options["played"] = m
            table = {a: risk(b, f, h[:k], a) for a in set(options.values())}
            reply = tuple(h[k + 1][1:3]) if k + 1 < len(h) else None
            taken = reply in table[m][1]
            c["human_took"] += int(taken)
            for name, a in options.items():
                event, attacks, flag = table[a]
                c[name + "_same"] += int(m == a)
                c[name + "_free"] += int(bool(attacks))
                c[name + "_flag"] += int(flag)
                c[name + "_lost_attack"] += int(
                    event[3] == 2 and 5 <= own_rank(game, a) <= 8
                )
                if taken:
                    status = target_outcome(m, reply, a, event, attacks)
                    c[name + "_target_" + status] += 1
                    c[name + "_same_reply"] += int(reply in attacks)
                    c[name + "_other_risk"] += int(status == "spared" and bool(attacks))
        if game.step(m) != e:
            raise ValueError("referee mismatch")
    if not game.is_terminal():
        raise ValueError("incomplete record")
    c[{-1: "loss", 0: "draw", 1: "win"}[game.get_rewards()[0]]] += 1
    return c


def own_rank(game, move):
    return game.get_observation(0)[0][move[0]]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--weights", type=Path, default=Path("configs/axis200.json"))
    a = p.parse_args()
    torch.set_num_threads(1)
    weights = Score(**json.loads(a.weights.read_text()))
    base = challenge191.load()[1].player
    total = Counter()
    for b, f, h in human(a.source):
        total.update(observe(b, f, h, base, weights))
    print(json.dumps(total, sort_keys=True))
