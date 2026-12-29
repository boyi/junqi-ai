"""Recheck a swap divergence and construct legal replies without the actual deal."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from random import Random

import torch
from junqi._engine import Game

from junqi.envs.game import rotate
from junqi.models.policy import load_actor
from junqi.search.blockade import analyze
from junqi.search.evidence import Evidence
from junqi.search.rescue import Defence
from junqi.search.sampling import match, opening
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.conditional_replay import changes
from scripts.last_exit_pairs import DUELS
from scripts.safe_replay import invariant
from scripts.teach_probe import best


def representatives(view, move):
    """Cover every feasible pair of initial target and responder ranks.

    A reply depends on these two identities, the visible occupancy and our
    pieces. One army per pair suffices to find a lethal reply if one exists.
    This is not an enumeration of all joint assignments for universal claims.
    """
    ev = Evidence(view.history)
    own = opening(view)[30:]
    target = ev.at.get(move[1])
    targets = [None] if target is None else sorted(ev.options[target])
    live = sorted(ev.at.values())
    covered = set()
    for rank in targets:
        for token in live:
            for reply in sorted(ev.options[token]):
                if token == target and rank != reply:
                    continue
                if (rank, token, reply) in covered:
                    continue
                options = dict(ev.options)
                if target is not None:
                    options[target] = [rank]
                options[token] = [reply]
                try:
                    army = match(
                        options, sorted(options, key=lambda t: len(options[t]))
                    )
                except ValueError:
                    continue
                covered.update((rank, other, army[other]) for other in live)
                yield [-army.get(i, 0) for i in range(30)] + own


def lethal_reply(view, move):
    """Independently verify certificates with the referee's move generator."""
    count = 0
    for board in representatives(view, move):
        sim = Simulation(board, view.history)
        if sim.decision() != view:
            raise ValueError("incompatible public prefix")
        count += 1
        sim.move(move)
        if sim.game.is_terminal():
            continue
        current, turn, _ = sim.game.get_global_state()
        # Resetting the clock here cannot hide or invent a win on this
        # ply, since both capture and blockade precede the draw. Recheck
        # any returned witness with the actual public clock as well.
        for reply in sim.game.get_legal_actions():
            referee = Game.position(current, turn)
            referee.step(reply)
            if referee.is_terminal() and referee.result()[0] == 1:
                sim.move(rotate(reply, 1))
                if not sim.game.is_terminal() or sim.game.result()[0] != 1:
                    raise ValueError("witness did not reproduce")
                return count, {
                    "initial": board,
                    "reply": reply,
                    "reason": sim.game.result()[1],
                }
    if not count:
        raise ValueError("no compatible army")
    return count, None


def examine(view, move):
    outlook = analyze(view, move)
    n, witness = lethal_reply(view, move)
    if outlook.can_lose != (witness is not None):
        raise ValueError("rank matching and full-deal replay disagree")
    return dict(**asdict(outlook), checked=n, witness=witness)


def divergence(row, event, players, duel):
    v = decision(row, event["t"])
    rng = Random(57061 + event["t"])
    chosen = {k: best(v, invariant(m, v, rng)) for k, m in players.items()}
    new, old = DUELS[duel]
    if (chosen[old], chosen[new]) != tuple(map(tuple, event["ms"])):
        raise ValueError("failed to reproduce swapped decisions")
    first = chosen["control"]
    candidate = chosen["cautious"]
    if first == candidate or chosen["exact"] not in (first, candidate):
        raise ValueError("unexpected last-exit divergence")
    before = examine(v, first)
    after = examine(v, candidate)
    if (chosen["exact"] != first) != (before["can_lose"] and not before["can_win"]):
        raise ValueError("incorrect exposure gate")
    d = Defence(v)
    if after["can_lose"] or not d.check([candidate], 1, True):
        raise ValueError("unverified replacement")
    for depth in (2, 3):
        if d.check([candidate], depth, False) or (
            d.check([first], depth, True) and not d.check([candidate], depth, True)
        ):
            raise ValueError("invalid continuation")
    return dict(**event, chosen=chosen, before=before, after=after)


def audit(path, players):
    rows = list(records(path))
    duel = path.parents[1].name
    forks = [divergence(rows[e["game"] - 1], e, players, duel) for e in changes(rows)]
    return {"duel": duel, "family": path.parent.name, "file": path.name, "forks": forks}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("control", "exact", "cautious", "folder"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    models = {k: load_actor(getattr(args, k)) for k in ("control", "exact", "cautious")}
    files = sorted(args.folder.glob("*/*/*.jsonl"))
    if {path.parents[1].name for path in files} != set(DUELS):
        p.error("expected three pairs of players")
    for path in files:
        print(json.dumps(audit(path, models)), flush=True)
