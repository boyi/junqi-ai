"""Screen recorded decisions for tactical mistakes using the pre-move view."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import moves
from junqi.agents.baselines import threats
from junqi.envs.game import CAMPS, Memory, private_setup, replay, rotate
from junqi.models.belief import possibilities
from junqi.search.endgame import terminal_moves
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.rescue import Defence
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
    if (
        v.quiet >= 8
        and len(v.history) >= 8
        and v.board[action[1]] == 0
        and all(
            v.history[-2 * n][1:3] == (action[::-1] if n % 2 else action)
            for n in range(1, 5)
        )
    ):
        counts["five_shuttle_moves"] += 1
    return counts


def breach_verdict(v, action, guard):
    """Separate a local exposure warning from a certified two-reply loss.

    The alternative must cover all compatible replies. A search that fails
    to prove a loss does not establish the existence of such a defence.
    """
    proof = Defence(v, guard)
    losing = proof.check(v.actions, 2, False)
    if len(losing) == len(v.actions):
        return "breach_all_moves_lose"
    if action in losing and proof.check(v.actions, 2, True):
        return "breach_proven_escape"
    return "breach_unresolved"


def sacrifice_verdict(v, action, guard):
    """Audit a certain material loss over the opponent's next two replies."""
    proof = Defence(v, guard)
    others = [m for m in v.actions if m != action]
    if (
        others
        and proof.check([action], 2, True)
        and len(proof.check(others, 2, False)) == len(others)
    ):
        return "sacrifice_only_defence"
    # A non-losing move must independently certify the defence. It may
    # still have other drawbacks or miss a winning attack.
    alternatives = sorted(guard.allowed - guard.losses - guard.hangs - guard.waste)
    if alternatives and proof.check(alternatives, 2, True):
        return "sacrifice_alternative_holds"
    return "sacrifice_unresolved"


def inspect_deep(v, action):
    """Check supported identities and the replies available before moving."""
    guard = Guard(v, Evidence(v.history))
    wins, losses, _ = terminal_moves(v, guard)
    counts = Counter()
    if guard.wins:
        counts["certain_flag"] += 1
        if action not in guard.wins:
            counts["missed_certain_flag"] += 1
    elif wins:
        counts["certain_terminal_win"] += 1
        if action not in wins:
            counts["missed_terminal_win"] += 1
    elif len(guard.danger) == 1 and guard.saves:
        counts["certain_defence"] += 1
        if action not in guard.saves:
            counts["missed_certain_defence"] += 1
    elif guard.mates:
        counts["forced_flag_next"] += 1
        if action not in guard.mates:
            counts["missed_forced_flag_next"] += 1
    if action in losses and not (guard.danger or guard.forced) and guard.allowed - losses:
        counts["avoidable_last_loss"] += 1
    if not (guard.danger or guard.forced or wins) and action in guard.allowed - losses:
        breaches = set()
        guard.exposure(v, None, breaches=breaches)
        if action in breaches:
            counts["exposed_flag_in_two"] += 1
            if guard.allowed - losses - breaches:
                # Keep the original screening count for historical reports.
                counts["avoidable_flag_in_two"] += 1
                counts[breach_verdict(v, action, guard)] += 1
    for label, candidates in (
        ("losing_attack", guard.losses),
        ("quiet_hanging_piece", guard.hangs),
        ("bomb_on_small_piece", guard.waste),
    ):
        if action in candidates and guard.allowed - candidates:
            counts[label] += 1
    if counts["losing_attack"]:
        counts[sacrifice_verdict(v, action, guard)] += 1
    return counts


def mine_losses(v, action, initial_target):
    """Post-game only. A surviving mine has never left its original cell."""
    i, j = action
    rank = v.board[i]
    if not (2 <= rank <= 9 and v.board[j] < 0 and not v.moved[j] and abs(initial_target) == 11):
        return Counter()
    counts = Counter(officer_hit_mine=1)
    if rank < 7:
        return counts
    counts["senior_hit_mine"] += 1
    if any(y == j and v.board[x] == 1 for x, y in v.actions):
        counts["engineer_already_reaches"] += 1
    elif any(x == i and y in CAMPS for x, y in v.actions):
        # Camps are off the railway. Removing the blocker suffices to
        # check access, independently of the policy's chosen destination.
        board = list(v.board)
        board[i] = 0
        if any(y == j and board[x] == 1 for x, y in moves(board, 0)):
            counts["could_clear_route"] += 1
    return counts


def inspect_game(rec, player="a", deep=False):
    replay(rec)
    side = rec["players"].index(player)
    mem = Memory(private_setup(rec["initial"], side), side, rec["first"])
    total = Counter(games=1)
    for k, event in enumerate(rec["events"]):
        if event[0] == side:
            v, action = mem.decision(), rotate(event[1:3], side)
            total.update(inspect(v, action))
            if deep:
                total.update(inspect_deep(v, action))
                if event[3] == 2:
                    total.update(mine_losses(v, action, rec["initial"][event[2]]))
                # Descriptive only. A win or a counterattack may justify
                # allowing an incursion. Never feed the reply to the policy.
                if k + 1 < len(rec["events"]):
                    reply = rotate(rec["events"][k + 1][1:3], side)
                    camp = v.board.index(12) - 10
                    if reply[1] == camp:
                        total["enemy_entered_flag_camp"] += 1
                        if any(j == camp for _, j in v.actions):
                            total["could_occupy_camp_first"] += 1
        mem.push(event)
    return total


def audit(folder, player="a", deep=False):
    total = Counter()
    for rec in records(folder / "replay.jsonl"):
        total.update(inspect_game(rec, player, deep))
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--player", choices=["a", "b"], default="a")
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    result = Counter()
    for folder in args.folders:
        result.update(audit(folder, args.player, args.deep))
    print(json.dumps(result, indent=2))
