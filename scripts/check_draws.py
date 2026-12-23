"""Offline experiment. Reconsider a quiet draw with a public material advantage."""

import argparse
import json
from pathlib import Path
from random import Random
from zlib import crc32

import torch

from junqi._engine import raids
from junqi.agents.inference import probabilities
from junqi.envs.game import replay, rotate
from junqi.models.policy import load_actor
from junqi.search.endgame import mobile, terminal_moves
from junqi.search.evidence import Evidence, ORIGINS
from junqi.search.guard import Guard
from junqi.search.returns import outcomes
from junqi.search.sampling import Sampler
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records


@torch.no_grad()
def alternative(search, v, original):
    """Only the player's observation enters this experimental decision."""
    if v.quiet != 69 or v.board[original[1]]:
        return original
    e = Evidence(v.history)
    guard = Guard(v, e)
    if guard.danger or guard.forced or mobile(v.board, 0) <= mobile(guard.possible, 1):
        return original
    wins, losses, _ = terminal_moves(v, guard)
    if wins:
        return original
    options = sorted(a for a in guard.allowed - losses if v.board[a[1]])
    pred = search.distribution(e, v.history).tolist()
    rows = dict(zip(ORIGINS, pred, strict=True))
    cells = {x: rows[t] for x, t in e.at.items()}
    risk = guard.exposure(v, cells)
    options = [a for a in options if not risk.get(a, 0)]
    if not options:
        return original
    x = outcomes(v, cells, guard, risk, options)
    q, _ = search.returns(*(torch.from_numpy(t)[None] for t in x))
    values = dict(zip(options, q[0].tolist(), strict=True))
    options = [a for a in options if values[a] > 0.5]
    sampler = Sampler(e, pred)
    rng = Random(crc32(str((v.board, v.history)).encode()))
    for _ in range(12):
        if not options:
            return original
        ranks = sampler.draw(rng)
        board = list(v.board)
        for cell, t in e.at.items():
            board[cell] = -ranks[t]
        danger = raids(board, v.quiet, options)
        options = [a for a, unsafe in zip(options, danger, strict=True) if not unsafe]
    return max(options, key=values.get, default=original)


def choose(actor, v):
    p = probabilities(actor, v)
    return v.actions[p.index(max(p))]


def compare(rec, actor, opponent, *, containment=None):
    """Follow a recorded game until the first changed decision, then play it out."""
    if sorted(rec["players"]) != ["a", "b"]:
        raise ValueError("expected two model opponents")
    replay(rec)
    side = rec["players"].index("a")
    window = range(24, 68) if containment is not None else (69,)
    quiet = checked = 0
    for ply, event in enumerate(rec["events"]):
        if quiet in window and event[0] == side:
            v = decision(rec, ply)
            move = choose(actor, v)
            if move != rotate(event[1:3], side):
                raise ValueError("original move does not match model A")
            checked += 1
            other = (
                choose(containment, v) if containment is not None
                else alternative(actor.search, v, move)
            )
            if other != move:
                # Only after the public choice can the referee resolve it
                # against the actual opening. Both policies still see masks.
                b = rec["initial"]
                sim = Simulation([-x for x in b[::-1]] if side else b, v.history)
                if sim.decision() != v:
                    raise ValueError("inconsistent replay prefix")
                sim.move(other)
                while not sim.game.is_terminal():
                    obs = sim.decision()
                    if sim.game.current_player() == 1:
                        sim.move(choose(opponent, obs))
                    elif containment is not None:
                        sim.move(choose(containment, obs))
                    else:
                        sim.move(alternative(actor.search, obs, choose(actor, obs)))
                winner, reason = sim.game.result()
                before = rec["result"][0]
                return checked, dict(
                    game=rec["game"], ply=ply + 1, original=move, action=other,
                    quiet=quiet, continuation=len(sim.prefix),
                    before=0.5 if before == 2 else int(before == side),
                    after=0.5 if winner == 2 else int(winner == 0), reason=reason,
                )
        quiet = quiet + 1 if not event[3] else 0
    return checked, None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--agent-a", required=True)
    p.add_argument("--agent-b", required=True)
    p.add_argument("--contain", action="store_true", help="test containment on top of A")
    args = p.parse_args()
    torch.set_num_threads(1)
    a, b = load_actor(args.agent_a), load_actor(args.agent_b)
    candidate = None
    if args.contain:
        if not getattr(getattr(a, "search", None), "endgame", False) or a.search.contain:
            p.error("agent A must use endgame guards with containment disabled")
        candidate = load_actor(args.agent_a)
        candidate.search.contain = True
    elif getattr(getattr(a, "search", None), "returns", None) is None:
        p.error("agent A must include a return network")
    for path in args.files:
        changes, decisions = [], 0
        for rec in records(path):
            n, diff = compare(rec, a, b, containment=candidate)
            decisions += n
            if diff is not None:
                changes.append(diff)
        print(json.dumps(dict(path=str(path), decisions=decisions, changes=changes)))
