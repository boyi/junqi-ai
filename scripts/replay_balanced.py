"""Replay missed defences, selecting both moves from the same private view."""

import argparse
import json
from pathlib import Path

import torch

from junqi._engine import raids, relays
from junqi.envs.game import replay, rotate
from junqi.search import balanced
from junqi.search.defences import sample
from junqi.search.evidence import Evidence
from junqi.search.relay import exposure
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.relay_replay import continuation
from scripts.verify_containment import load_pair, read_run


def predictions(new, old, v):
    """Hold the reference action fixed to count changes in alarm coverage."""
    e = Evidence(v.history)
    rows = old.search.distribution(e, v.history).tolist()
    moves = [choose(model, v) for model in (old, new)]
    alarms = []
    draws = (balanced.sample,) if new.search.pooled else (sample, balanced.sample)
    for draw in draws:
        solo, extra = exposure(v, list(draw(v, e, rows)), moves)
        alarms.append(dict(solo=solo, extra=extra))
    return moves, alarms


def inspect(new, old, opponent, game, case):
    k = case["ply"] - 1
    side = game["players"].index("a")
    if not 0 <= k < len(game["events"]) or game["events"][k][0] != side:
        raise ValueError("expected a base decision")
    v = decision(game, k)
    moves, alarms = predictions(new, old, v)
    if moves[0] != rotate(game["events"][k][1:3], side) or list(moves[0]) != case["move"]:
        raise ValueError("reference action mismatch")
    board = replay(game, k).get_global_state()[0]
    if side:
        board = [-x for x in board[::-1]]
    actual = relays(board, v.quiet, moves)
    single = raids(board, v.quiet, moves)
    if not actual[0] or case["relay_only"] == single[0]:
        raise ValueError("reference exposure mismatch")
    result = dict(case, moves=moves, alarms=alarms, actual=actual, single=single)
    if moves[0] != moves[1]:
        # Freeze both subsequent policies to the recorded matchup.
        initial = game["initial"]
        if side:
            initial = [-x for x in initial[::-1]]
        lines = [continuation(initial, v, m, old, opponent) for m in moves]
        winner, reason = game["result"]
        score = 0.5 if winner == 2 else float(winner == side)
        if (lines[0]["score"], lines[0]["reason"], lines[0]["length"]) != (
            score, reason, len(game["events"]) - k
        ):
            raise ValueError("original continuation mismatch")
        result.update(lines=lines)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("candidate", "base", "opponent", "cases"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--switch", choices=["balanced", "pooled"], default="balanced")
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, args.switch)
    _, opponent = load_pair(args.base, args.opponent, "balanced" if args.switch == "pooled" else "relay")
    folder = None
    for case in records(args.cases):
        if case["player"] != "a":
            continue
        if folder != case["folder"]:
            folder = case["folder"]
            games, _ = read_run(Path(folder), "b")
        result = inspect(new, old, opponent, games[case["game"] - 1], case)
        print(json.dumps(result), flush=True)
