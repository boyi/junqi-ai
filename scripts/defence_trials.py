"""Replay masked regression cases or replace just one action in a recorded duel."""

import argparse
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

import torch

from junqi._engine import raids
from junqi.envs.game import replay, rotate
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.compare_moves import finish
from scripts.confirm_candidate import prefix
from scripts.verify_containment import defence_decision, load_pair, read_run


def check(candidate, base, case):
    v = prefix(case)
    if v != prefix(case, 1):
        raise ValueError("side-dependent observation")
    moves = [tuple(m) for m in case["moves"]]
    info = defence_decision(candidate, base, v)
    fields = ("solo", "extra", "check_solo", "check_extra") if candidate.search.relay else (
        "counts", "check",
    )
    if (not info or info["moves"] != moves or info["accept"] != case["accept"]
            or any(info[k] != case[k] for k in fields)
            or (info["weight"] == 0) != case["pruned"]):
        raise ValueError(f"unexpected defence analysis at {case['origin']}")
    for w in [v, replace(v, actions=v.actions[::-1])]:
        if choose(base, w) != moves[0] or choose(candidate, w) != moves[int(case["accept"])]:
            raise ValueError("policy changed under action permutation")
    return info


def trial(candidate, base, opponent, game, ply):
    k = ply - 1
    side = game["players"].index("a")
    if k < 0 or k >= len(game["events"]) or game["events"][k][0] != side:
        raise ValueError("bad decision index")
    v = decision(game, k)
    original = rotate(game["events"][k][1:3], side)
    if choose(base, v) != original:
        raise ValueError("recorded move not reproduced by control")
    move = choose(candidate, v)
    if move == original and not candidate.search.relay:
        return
    info = defence_decision(candidate, base, v)
    if not info and move == original:
        return
    if (not info or info["moves"][0] != original
            or info["moves"][int(info["accept"])] != move):
        raise ValueError("move not explained by defence comparison")

    # Only after both policies commit may the referee inspect the real board.
    board = replay(game, k).get_global_state()[0]
    initial = game["initial"]
    if side:
        board = [-x for x in board[::-1]]
        initial = [-x for x in initial[::-1]]
    winner = game["result"][0]
    score = 0.5 if winner == 2 else float(winner == side)
    if finish(initial, v, original, (base, opponent)) != score:
        raise ValueError("original score not reproduced")
    if candidate.search.relay:
        from junqi._engine import relays
        from scripts.relay_replay import continuation

        # Also audit rejected proposals. The suggested action is forced once
        # in both branches, then each policy continues from its own view.
        suggested = info["moves"][1]
        return dict(
            game=game["game"], ply=ply, original=score,
            actual=raids(board, v.quiet, info["moves"]),
            actual_relay=relays(board, v.quiet, info["moves"]),
            single=continuation(initial, v, suggested, base, opponent),
            continued=continuation(initial, v, suggested, candidate, opponent), **info,
        )
    return dict(
        game=game["game"], ply=ply, original=score,
        actual=raids(board, v.quiet, info["moves"]),
        outcome=finish(initial, v, move, (base, opponent)), **info,
    )


def trials(candidate, base, opponent, path):
    @lru_cache(maxsize=1)
    def games(folder):
        return read_run(folder, "b")[0]

    seen = set()
    for q in records(path):
        folder, game, ply = Path(q["folder"]), q["game"], q["ply"]
        rows = games(folder)
        key = folder.resolve(), game, ply
        if key in seen or not 1 <= game <= len(rows):
            raise ValueError("duplicate or missing decision")
        seen.add(key)
        info = trial(candidate, base, opponent, rows[game - 1], ply)
        if info:
            yield dict(folder=str(folder), **info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--opponent", type=Path)
    p.add_argument("--relay", action="store_true", help="compare 021 to 020, with 019 opposing")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cases", type=Path)
    mode.add_argument("--decisions", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "relay" if args.relay else "defences")
    if args.cases:
        for name, case in json.loads(args.cases.read_text()).items():
            print(json.dumps({"case": name, **check(new, old, case)}))
    else:
        if not args.opponent:
            p.error("--decisions needs --opponent")
        _, opponent = load_pair(args.base, args.opponent, "defences" if args.relay else "confirm")
        for info in trials(new, old, opponent, args.decisions):
            print(json.dumps(info), flush=True)
