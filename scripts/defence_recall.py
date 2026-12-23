"""Check defences excluded before the two-action comparison.

Default to a hindsight screen of losses. As a control, sample the first
eligible approach in every game without conditioning on the result.
"""

import argparse
import json
from pathlib import Path
from random import Random

import torch

from junqi._engine import raids
from junqi.agents.inference import probabilities
from junqi.envs.game import BASES, Memory, private_setup, replay, rotate
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.sampling import Sampler
from junqi.training.branches import decision
from scripts.check_draws import choose
from scripts.compare_moves import finish
from scripts.verify_containment import load_pair, read_run


@torch.no_grad()
def candidates(base, v, seed, draws):
    """All unforced tactical options, sorted by the frozen policy then square."""
    if draws < 1:
        raise ValueError("expected positive draws")
    evidence = Evidence(v.history)
    guard = Guard(v, evidence)
    wins, losses, _ = terminal_moves(v, guard)
    if guard.forced or guard.danger or wins:
        return
    allowed = guard.allowed - losses
    if len(allowed) < 2:
        return
    weights = dict(zip(v.actions, probabilities(base, v), strict=True))
    moves = sorted(allowed, key=lambda m: (-weights[m], m))
    sampler = Sampler(evidence, base.search.distribution(evidence, v.history).tolist())
    rng = Random(seed)
    counts = [0] * len(moves)
    for _ in range(draws):
        guess = sampler.draw(rng)
        board = list(v.board)
        for cell, token in evidence.at.items():
            board[cell] = -guess[token]
        for j, unsafe in enumerate(raids(board, v.quiet, moves)):
            counts[j] += unsafe
    return moves, sum(weights[m] > 0 for m in moves), counts


def inspect(record, candidate, base, seed, draws):
    side = record["players"].index("a")
    if record["result"] != [1 - side, "flag"]:
        return
    events = record["events"]
    for k in range(max(0, len(events) - 6), len(events)):
        if events[k][0] != side:
            continue
        action = rotate(events[k][1:3], side)
        v = decision(record, k)
        # The referee filters which observed losses to study, never which
        # alternative to test. Reset the sampler for every public prefix.
        board = replay(record, k).get_global_state()[0]
        if side:
            board = [-x for x in board[::-1]]
        if not raids(board, v.quiet, [action])[0]:
            continue
        result = candidates(base, v, seed, draws)
        if result is None:
            continue
        moves, positive, counts = result
        j = counts.index(min(counts))
        unsafe = raids(board, v.quiet, moves)
        if all(unsafe):
            continue
        if action != choose(candidate, v):
            raise ValueError("candidate does not reproduce the exposed move")
        # Freeze both continuation policies. No recorded future event enters
        # either player. Check deterministic replay of the original branch.
        initial = record["initial"]
        if side:
            initial = [-x for x in initial[::-1]]
        if finish(initial, v, action, (candidate, base)) != 0:
            raise ValueError("original branch did not reproduce loss")
        yield dict(
            game=record["game"], ply=k + 1, move=action, positive=positive,
            choices=len(moves), rank=unsafe.index(False) + 1,
            risk_only=moves[j], risk_count=counts[j], safe=not unsafe[j],
            outcome=finish(initial, v, moves[j], (candidate, base)),
        )


def first_approach(record, candidate, base, seed, draws):
    """Use one decision per game, even if all moves have identical risk."""
    side = record["players"].index("a")
    initial = record["initial"]
    memory = Memory(private_setup(initial, side), side, record["first"])
    for k, event in enumerate(record["events"]):
        if event[0] == side:
            v = memory.decision()
            if v.quiet < 24 and any(v.board[i] < 0 for i in range(40, 60) if i not in BASES):
                result = candidates(base, v, seed, draws)
                if result:
                    break
        memory.push(event)
    else:
        return

    moves, positive, counts = result
    action = choose(candidate, v)
    if action != rotate(event[1:3], side):
        raise ValueError("candidate does not reproduce the recorded move")
    i = moves.index(action)
    j = counts.index(min(counts))
    # Preserve the original action on a risk tie. Only now use the referee
    # and recorded result to score both decisions on the same real layout.
    if counts[i] == counts[j]:
        j = i
    board = replay(record, k).get_global_state()[0]
    if side:
        board = [-x for x in board[::-1]]
        initial = [-x for x in initial[::-1]]
    unsafe = raids(board, v.quiet, moves)
    winner = record["result"][0]
    original = 0.5 if winner == 2 else float(winner == side)
    outcome = original
    if i != j:
        if finish(initial, v, action, (candidate, base)) != original:
            raise ValueError("original continuation diverged")
        outcome = finish(initial, v, moves[j], (candidate, base))
    yield dict(
        game=record["game"], ply=k + 1, move=action, positive=positive,
        choices=len(moves), rank=None if all(unsafe) else unsafe.index(False) + 1,
        risk_only=moves[j], counts=[counts[i], counts[j]], actual=[unsafe[i], unsafe[j]],
        original=original, outcome=outcome,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=361711)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--first-approach", action="store_true",
                        help="check the first eligible intrusion per game, including wins and draws")
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    new, old = load_pair(args.candidate, args.base, "confirm")
    probe = first_approach if args.first_approach else inspect
    for folder in args.folders:
        games, _ = read_run(folder, "b")
        for game in games:
            for row in probe(game, new, old, args.seed, args.draws):
                print(json.dumps(dict(folder=str(folder), **row)), flush=True)
