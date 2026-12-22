"""Screen recorded decisions for tactical mistakes using the pre-move view."""

import argparse
from collections import Counter
import json
from pathlib import Path

from junqi.agents.baselines import threats
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.belief import possibilities
from junqi.training.storage import records


def removes(attacker, enemy):
    return (
        attacker == 10 or enemy in (10, 12) or (attacker == 1 and enemy == 11) or attacker >= enemy
    )


def inspect(v, action):
    """Check the recorded choice independently of network scores and policy masks."""
    known = possibilities(v.history)
    danger = threats(v)
    wins, saves, losing = set(), set(), set()
    for src, dst in v.actions:
        if v.board[dst] >= 0:
            continue
        ranks = known[dst]
        if ranks == [12]:
            wins.add((src, dst))
        outcomes = [removes(v.board[src], rank) for rank in ranks]
        if not any(outcomes):
            losing.add((src, dst))
        if dst in danger and all(outcomes):
            saves.add((src, dst))
    counts = Counter(decisions=1)
    if wins:
        kind = "revealed" if -12 in v.board else "deduced"
        counts[kind] += 1
        if action not in wins:
            counts["missed_" + kind] += 1
    elif len(danger) == 1 and saves:
        counts["defendable"] += 1
        if action not in saves:
            counts["missed_defence"] += 1
    if action in losing:
        counts["certain_loss_of_piece"] += 1
        if len(losing) < len(v.actions):
            counts["avoidable_loss_of_piece"] += 1
        if known[action[1]] == [11]:
            counts["known_mine"] += 1
    if v.quiet >= 8 and len(v.history) >= 8 and v.board[action[1]] == 0:
        if all(v.history[-2 * n][1:3] == (action[::-1] if n % 2 else action) for n in range(1, 5)):
            counts["five_shuttle_moves"] += 1
    return counts


def audit(folder, player="a"):
    total = Counter()
    for rec in records(folder / "replay.jsonl"):
        replay(rec)
        side = rec["players"].index(player)
        mem = Memory(private_setup(rec["initial"], side), side, rec["first"])
        total["games"] += 1
        for event in rec["events"]:
            if event[0] == side:
                total.update(inspect(mem.decision(), rotate(event[1:3], side)))
            mem.push(event)
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--player", choices=["a", "b"], default="a")
    args = parser.parse_args()
    result = Counter()
    for folder in args.folders:
        result.update(audit(folder, args.player))
    print(json.dumps(result, indent=2))
