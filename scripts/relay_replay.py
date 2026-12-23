"""Reproduce the conditional outcomes and find later missed handoffs."""

import argparse
import json
from pathlib import Path

import torch

from junqi._engine import raids, relays
from junqi.envs.game import rotate
from junqi.search.defences import sample
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.relay import exposure
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from scripts.check_draws import choose
from scripts.verify_containment import defence_decision, load_pair, read_run


def continuation(initial, v, move, actor, opponent):
    """Play out first. Only the post-game audit may consult actual ranks."""
    sim = Simulation(initial, v.history)
    if sim.decision() != v:
        raise ValueError("different observation")
    sim.move(move)
    while not sim.game.is_terminal():
        policy = opponent if sim.game.current_player() else actor
        sim.move(choose(policy, sim.decision()))
    score = (1 + sim.game.get_rewards()[0]) / 2
    history = sim.history[len(v.history):]
    audit = Simulation(initial, v.history)
    flags = []
    for offset, event in enumerate(history):
        side, i, j = event[:3]
        if side == 0:
            b, _, quiet = audit.game.get_global_state()
            if relays(b, quiet, [(i, j)])[0]:
                w = audit.decision()
                g = Guard(w, Evidence(w.history))
                wins, losses, _ = terminal_moves(w, g)
                allowed = sorted(g.allowed - losses)
                alternative = not (wins or g.forced or g.danger) and not all(
                    relays(b, quiet, allowed)
                )
                flags.append(dict(
                    offset=offset, move=[i, j], solo=raids(b, quiet, [(i, j)])[0],
                    alternative=alternative,
                    any_escape=not all(relays(b, quiet, w.actions)),
                ))
        audit.move(rotate((i, j), side))
    if audit.history != sim.history or audit.game.result() != sim.game.result():
        raise ValueError("post-game replay mismatch")
    return dict(score=score, reason=sim.game.result()[1], length=len(history), threats=flags)


def veto(candidate, base, game, ply):
    """Recheck one rejected proposal in a direct 021 versus 020 match."""
    k = ply - 1
    side = game["players"].index("a")
    if not 0 <= k < len(game["events"]) or game["events"][k][0] != side:
        raise ValueError("expected a 021 decision")
    v = decision(game, k)
    info = defence_decision(candidate, base, v)
    if not info or info["accept"]:
        raise ValueError("no veto at this decision")
    original, alternative = info["moves"]
    if choose(candidate, v) != original or original != rotate(game["events"][k][1:3], side):
        raise ValueError("veto did not reproduce the recorded move")
    e = Evidence(v.history)
    rows = base.search.distribution(e, v.history).tolist()
    estimates = []
    for tag in ("relay-extra", "relay-fresh"):
        boards = list(sample(v, e, rows, tag=tag, count=128))
        solo, extra = exposure(v, boards, info["moves"])
        estimates.append(dict(solo=solo, extra=extra))

    initial = game["initial"]
    if side:
        initial = [-x for x in initial[::-1]]
    original_line = continuation(initial, v, original, candidate, base)
    winner, reason = game["result"]
    score = 0.5 if winner == 2 else float(winner == side)
    if (original_line["score"], original_line["reason"], original_line["length"]) != (
        score, reason, len(game["events"]) - k
    ):
        raise ValueError("original continuation mismatch")
    return dict(
        **info, estimates=estimates, original=original_line,
        alternative=continuation(initial, v, alternative, candidate, base),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("candidate", "base", "run"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--game", required=True, type=int)
    p.add_argument("--ply", required=True, type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "relay")
    games, _ = read_run(args.run, "b")
    if not 1 <= args.game <= len(games):
        p.error("invalid game number")
    print(json.dumps(veto(new, old, games[args.game - 1], args.ply), indent=2))
