"""Change the unobserved army at 177-103 or 147-43. Both policies resume with empty plans."""

import argparse
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup
from junqi.models.flag_signal import draws, public
from junqi.search import relay_guard, secured_attack
from scripts import mine_guard_rival
from scripts.branch_audit import unchanged
from scripts.relay_audit import fixture
from scripts.secured_attack_trial import baseline, games


def replay(b, f, h, seat, change, counter):
    army, first, raw = games.orient(b, f, list(h), seat)
    game = Game(army, first)
    for e in raw:
        if game.step(tuple(e[1:3])) != e:
            raise ValueError("different prefix")
    base = secured_attack.Player(baseline())
    rival = mine_guard_rival.Rival() if counter else games.ev.web.player
    players = (relay_guard.Player(base) if change else base, rival)
    own = [private_setup(army, s) for s in (0, 1)]
    pending = [None, None]
    while not game.is_terminal():
        s = game.current_player()
        m, pending[s] = players[s ^ seat].step(own[s], s, first, raw, pending[s])
        raw.append(game.step(m))
    _, _, line = games.orient(army, first, raw, seat)
    y = (game.get_rewards()[seat] + 1) / 2
    if line[: len(h)] != h or games.ev.arena.result(b, f, line) != y:
        raise ValueError("different referee result")
    return y, line[len(h) :]


def run(item):
    i, b, counter = item
    v, old = fixture(counter)
    h = public(v)
    f = h[0][0]
    list(unchanged(v, b, f, h))
    row = {"draw": i}
    for change, expected in ((False, old), (True, (59, 54) if counter else (21, 17))):
        a, z = (replay(b, f, h, seat, change, counter) for seat in (0, 1))
        if a != z or tuple(a[1][0][1:3]) != expected:
            raise ValueError("different seat or first action")
        row["after" if change else "before"] = a
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--counter", action="store_true")
    a = p.parse_args()
    v, _ = fixture(a.counter)
    armies = list(draws(v, 8, 19105 if a.counter else 19104))
    if len(set(map(tuple, armies))) != len(armies):
        raise ValueError("duplicate formation")
    games.write(
        a.output, a.workers, run, ((i, b, a.counter) for i, b in enumerate(armies, 1))
    )
