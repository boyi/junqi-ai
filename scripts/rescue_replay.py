"""Audit a frozen policy, fork public decisions and check paired games for 036."""

import argparse
import json
from collections import Counter
from pathlib import Path
from random import Random

import torch

from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import load_actor
from junqi.search.rescue import Defence
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.check_draws import choose
from scripts.safe_replay import invariant


def screened(view, move, counts, proof=None):
    proof = proof or Defence(view)
    counts["decisions"] += 1
    for depth in (1, 2, 3):
        if not proof.check([move], depth, False):
            continue
        counts[f"loss_{depth}"] += 1
        held = proof.check(view.actions, depth, True)
        if held:
            counts[f"escape_{depth}"] += 1
            return depth, held
        break
    return None


def finish(board, v, move, actor, opponent, depth):
    # The complete board goes only to the referee, after fixing the first move.
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("unexpected pre-move observation")
    sim.move(move)
    follow = []
    while not sim.game.is_terminal():
        away = sim.game.current_player()
        state = sim.decision()
        m = choose(opponent if away else actor, state)
        if not away and len(follow) < depth - 1:
            holds = Defence(state).check([m], depth - 1 - len(follow), True)
            follow.append(dict(move=m, held=bool(holds)))
        sim.move(m)
    _, reason = sim.game.result()
    return dict(
        score=(1 + sim.game.get_rewards()[0]) / 2,
        reason=reason,
        plies=len(sim.history) - len(v.history),
        follow=follow,
    )


def verify_suffix(rec, ply, base, opponent):
    # Verify both frozen policies on the recorded continuation, including
    # the first choice, from each player's own observation.
    side = rec["players"].index("new")
    for step in range(ply, len(rec["events"])):
        event = rec["events"][step]
        actor = base if event[0] == side else opponent
        move = choose(actor, decision(rec, step))
        if move != rotate(event[1:3], event[0]):
            raise ValueError("historical policy mismatch")


def archive(folder, actor, base, opponent):
    counts = Counter()
    cases = []
    for path in sorted(folder.glob("*.jsonl")):
        for rec in records(path):
            replay(rec)
            side = rec["players"].index("new")
            counts["games"] += 1
            mem = Memory(private_setup(rec["initial"], side), side, rec["first"])
            checked = False
            for ply, event in enumerate(rec["events"]):
                if event[0] == side:
                    view = mem.decision()
                    old = rotate(event[1:3], side)
                    finding = screened(view, old, counts)
                    if finding:
                        depth, held = finding
                        if not checked:
                            verify_suffix(rec, ply, base, opponent)
                            checked = True
                        move = choose(actor, view)
                        if move not in held:
                            raise ValueError("did not select a certified defence")
                        board = rec["initial"]
                        if side:
                            board = [-x for x in board[::-1]]
                        one = finish(board, view, move, base, opponent, depth)
                        full = finish(board, view, move, actor, opponent, depth)
                        if any(not step["held"] for step in full["follow"]) or (
                            full["score"] == 0 and full["plies"] <= 2 * depth
                        ):
                            raise ValueError("defence did not hold")
                        winner = rec["result"][0]
                        cases.append(
                            dict(
                                file=path.name,
                                game=rec["game"],
                                ply=ply + 1,
                                depth=depth,
                                old=old,
                                move=move,
                                steps=len(rec["events"]) - ply,
                                score=0.5 if winner == 2 else int(winner == side),
                                one=one,
                                full=full,
                            )
                        )
                mem.push(event)
    if not counts["games"]:
        raise ValueError("empty archive")
    return dict(counts=counts, cases=cases)


def first_change(left, right, actor, base, rng):
    if (
        left["initial"] != right["initial"]
        or left["first"] != right["first"]
        or left["players"] != right["players"][::-1]
    ):
        raise ValueError("not a colour swap")
    if left["events"] == right["events"]:
        return None
    t = next(i for i, (x, y) in enumerate(zip(left["events"], right["events"])) if x != y)
    side = left["events"][t][0]
    new, old = (left, right) if left["players"][side] == "new" else (right, left)
    v = decision(new, t)
    m = rotate(new["events"][t][1:3], side)
    prev = rotate(old["events"][t][1:3], side)
    weights = invariant(actor, v, rng)
    if (
        v != decision(old, t)
        or m != v.actions[weights.index(max(weights))]
        or choose(base, v) != prev
    ):
        raise ValueError("could not reproduce first divergence")
    baseline = (lambda state: choose(base, state)) if actor.search.committed else None
    report = Defence(v).alternatives(prev, baseline)
    if report is None or m not in report[2]:
        raise ValueError("unjustified replacement")

    def score(r):
        winner = r["result"][0]
        return 0.5 if winner == 2 else int(winner == side)

    return dict(
        ply=t + 1,
        game=new["game"],
        old=prev,
        move=m,
        depth=report[0],
        reason=report[1],
        delta=score(new) - score(old),
    )


def paired(folder, actor, base, seen):
    counts = Counter()
    changes = []
    rng = Random(4536)
    for path in sorted(folder.glob("*.jsonl")):
        batch = list(records(path))
        if len(batch) != 32:
            raise ValueError("expected eight complete boards")
        for start in range(0, len(batch), 4):
            group = batch[start : start + 4]
            board = tuple(group[0]["initial"])
            if board in seen:
                raise ValueError("repeated opening")
            seen.add(board)
            for i, r in enumerate(group):
                replay(r)
                side = r["players"].index("new")
                if tuple(r["initial"]) != board or (side, r["first"]) != divmod(i, 2):
                    raise ValueError("unpaired game")
                times = [k for k, e in enumerate(r["events"]) if e[0] == side]
                mid = times[len(times) // 2]
                for k in times:
                    v = decision(r, k)
                    m = rotate(r["events"][k][1:3], side)
                    proof = Defence(v)
                    screened(v, m, counts, proof)
                    guard = proof.guard
                    if m in guard.hangs and guard.allowed - guard.hangs:
                        counts["hang"] += 1
                        prev = choose(base, v)
                        baseline = (
                            (lambda state: choose(base, state)) if actor.search.committed else None
                        )
                        reason = proof.alternatives(prev, baseline)
                        if reason and m in reason[2] and reason[2] <= guard.hangs:
                            counts["all_held_hang"] += 1
                            if proof.check([prev], reason[0], False):
                                counts["hang_vs_forced_loss"] += 1
                    if k == mid:
                        dist = invariant(actor, v, rng)
                        if v.actions[dist.index(max(dist))] != m:
                            raise ValueError("midgame action changed")
                        counts["invariant"] += 1
            for first in (0, 1):
                event = first_change(group[first], group[first + 2], actor, base, rng)
                if event:
                    changes.append(dict(file=path.name, **event))
    if not counts["invariant"]:
        raise ValueError("empty evaluation")
    return dict(counts=counts, changes=changes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument(
        "--opponent", type=Path, help="fork old games against this historical opponent"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    candidate = load_actor(args.model)
    base = load_actor(args.base)
    seen = set()
    for folder in args.folders:
        if args.opponent:
            results = archive(folder, candidate, base, load_actor(args.opponent))
        else:
            results = paired(folder, candidate, base, seen)
        print(json.dumps(dict(folder=folder.name, **results)), flush=True)
