"""Independent public branch checks for games 177-103 and 147-43, using only the visible prefix."""

import json
from collections import Counter
from pathlib import Path

from junqi._engine import coverage_status, moves

from junqi.envs.game import reconstruct
from junqi.search.evidence import Evidence
from junqi.search.sampling import supported
from scripts.route_check import State, advance, replies


def fixture(counter=False):
    raw = json.loads(
        Path(
            "tests/relay_counter.json" if counter else "tests/relay_guard.json"
        ).read_text()
    )
    h = raw["history"]
    return reconstruct([0] * 30 + raw["own"], 0, h[0][0], h), tuple(raw["old"])


def loss(s, m, stats, step=1, attackers=(31, 53)):
    # Any possible flag capture refutes a forced loss.
    if 12 in s.known.get(m[1], ()) or m not in moves(s.board, 0):
        raise ValueError("illegal proposal or counterattack")
    for _, away in advance(s, m):
        if away.quiet >= 70:
            raise ValueError("draw before attack")
        # After the mine falls, take the flag immediately unless the
        # engineer was removed. In that case send in the second attacker.
        if step == 1:
            attack = attackers[0], 51
        elif away.board[51] < 0:
            attack = 51, 56
        else:
            attack = attackers[1], 51
        actual = dict(replies(away)).get(attack)
        if actual is None or actual != away.known[attack[0]]:
            raise ValueError("attacker may not be able to move")
        if attack == (51, 56):
            if away.board[56] != 12:
                raise ValueError("missing flag")
            stats[f"flag_{step}"] += 1
            continue
        if step >= 3:
            raise ValueError("failed attack")
        for _, home in advance(away, attack, actual):
            if home.quiet >= 70:
                raise ValueError("quiet clock expired")
            actions = moves(home.board, 0)
            if not actions:
                stats["blockade"] += 1
            for move in actions:
                loss(home, move, stats, step + 1, attackers)


def pick(s, actions, depth):
    # Use the Rust query to *suggest* a shared continuation, then check
    # it separately against all opponent moves and all outcomes below.
    masks = [0] * 60
    for i, ranks in s.known.items():
        masks[i] = sum(1 << r for r in ranks)
    for m in actions:
        if coverage_status(s.board, masks, s.quiet, m, depth, 1000000):
            return m
    raise ValueError("missing defence")


def hold(s, m, stats, depth=3):
    if m not in moves(s.board, 0):
        raise ValueError("illegal defence")
    stats["decisions"] += 1
    for _, away in advance(s, m):
        if away.quiet >= 70:
            stats["draw"] += 1
            continue
        for attack, ranks in replies(away):
            # advance raises on a possible enemy flag capture.
            for _, home in advance(away, attack, ranks):
                legal = moves(home.board, 0)
                if not legal:
                    raise ValueError("blockaded")
                if depth == 1 or home.quiet >= 70:
                    stats["safe_leaves"] += 1
                else:
                    hold(home, pick(home, legal, depth - 1), stats, depth - 1)


def verify(counter=False):
    v, old = fixture(counter)
    s = State(list(v.board), supported(Evidence(v.history)), v.quiet)
    before, after = Counter(), Counter()
    loss(s, old, before, attackers=(53, 52) if counter else (31, 53))
    hold(s, (59, 54) if counter else (21, 17), after)
    return dict(before), dict(after)


if __name__ == "__main__":
    for counter in (False, True):
        print(verify(counter), flush=True)
