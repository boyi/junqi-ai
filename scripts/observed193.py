"""On the recording host only. Return aggregate counts from consented 114 games."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi import challenge191
from junqi.challenge119 import reverse
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.flag_signal import draws, public
from junqi.search import mine_guard, rail_alarm, relay_guard
from junqi.search.rescue import Defence
from scripts import conditional192
from scripts.branch_audit import unchanged
from scripts.reexposure_audit import human


def threat(v, old):
    gate = v.board.index(12) - 5
    if v.board[gate] != 11:
        return
    b = list(v.board)
    i, j = old
    b[j], b[i] = b[i], 0
    known = Defence(v).guard.known
    sources = {
        x for x, ranks in known.items() if 1 in ranks and rail_alarm.reaches(b, x, gate)
    }
    if not sources:
        return
    return (
        gate,
        sources,
        relay_guard.alarm(v, old) is not None,
        conditional192.possible(v, old) is not None,
    )


def replay(player, own, first, prefix, v, old, x, gate):
    # Diagnostic, selected by the observed clearance. Pass neither the
    # selected attacker nor the recorded reply to the cold-start player.
    a, post = player.step(own, 0, first, prefix)
    b, other = player.step(own[::-1], 1, first ^ 1, [reverse(e) for e in prefix])
    if rotate(b, 1) != a or post != other:
        raise ValueError("asymmetric decision")
    for b in draws(v, 4, 19304):
        for args in unchanged(v, b, first, public(v)):
            action, plan = player.step(*args)
            if rotate(action, args[1]) != a or plan != post:
                raise ValueError("changed defence under hidden substitution")
    d = Defence(v)
    branches = rail_alarm.after(v, a, d.guard.known)
    possible = any(w[x] < 0 and rail_alarm.reaches(w, x, gate) for w in branches)
    return Counter(
        same_move=int(a == old),
        alternative_blocks=int(bool(branches) and not possible),
        original_covers_three=int(mine_guard.holds(d, old, 3, 50000)),
        alternative_covers_three=int(mine_guard.holds(d, a, 3, 50000)),
        original_covers_two=int(mine_guard.holds(d, old, 2)),
        alternative_covers_two=int(mine_guard.holds(d, a, 2)),
        available_cover_two=int(any(mine_guard.holds(d, m, 2) for m in v.actions)),
    )


def count(own, first, events, player=None):
    mem = Memory(own, 0, first)
    c = Counter(games=1)
    for k, e in enumerate(events):
        if e[0] == 0 and e[3] == 0 and k + 1 < len(events):
            c["quiet"] += 1
            danger = threat(mem.decision(), tuple(e[1:3]))
            if danger:
                gate, sources, known, possible = danger
                c["reachable"] += 1
                c["confirmed_relay"] += known
                c["possible_relay"] += possible
                # Only score observed replies after freezing the warning.
                _, x, y, outcome = events[k + 1][:4]
                if x in sources and y == gate and outcome == 1:
                    c["cleared"] += 1
                    c["after_relay_warning"] += known or possible
                    reply = events[k + 2] if k + 2 < len(events) else None
                    c["recaptured"] += int(
                        bool(reply and reply[2] == gate and reply[3] in (1, 3))
                    )
                    lost = any(a[0] and a[3] == 4 for a in events[k + 1 : k + 7])
                    c["lost_flag_within_three"] += lost
                    if player is not None:
                        result = replay(
                            player,
                            own,
                            first,
                            events[:k],
                            mem.decision(),
                            tuple(e[1:3]),
                            x,
                            gate,
                        )
                        c.update(result)
                        if lost:
                            c["blocked_on_loss"] += result["alternative_blocks"]
                            c["three_on_loss"] += result["alternative_covers_three"]
        mem.push(e)
    c["games_with_reach"] = int(c["reachable"] > 0)
    c["games_with_clearance"] = int(c["cleared"] > 0)
    return c


def summarize(records, player=None):
    totals = Counter()
    for b, f, h in records:
        totals.update(count(private_setup(b, 0), f, h, player))
    return dict(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    torch.set_num_threads(1)
    print(summarize(human(p.parse_args().source), challenge191.load()[1].player))
