"""Screen previous controls, then let both players decide from the opening."""

import argparse
import json
from functools import partial
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import flag_tempo, second_runner
from scripts import mine_guard_rival, save_trial
from scripts.flag_location_rows import games


def selected(g, hold_home):
    h = g["events"]
    for t, (s, _, dst, outcome, *_) in enumerate(h):
        if s or dst not in (1, 3):
            continue
        if outcome == 4 or t + 2 >= len(h):
            break
        v = reconstruct(private_setup(g["board"], 0), 0, g["first"], h[: t + 2])
        if hold_home and second_runner.home_reply(v):
            return False
        actor = games.ev.web.player.actor
        old = tuple(h[t + 2][1:3])
        route = second_runner.proposal(actor, v, old)
        return route and second_runner.accept(
            second_runner.evaluate(actor, v, old, route)
        )


def replay(g, *, hold_home):
    b, f = g["board"], g["first"]

    def players(change):
        base = flag_tempo.Player(save_trial.incumbent(), flag_tempo.load("."))
        rival = mine_guard_rival.Rival() if g["group"] == "182" else games.ev.web.player
        return (
            second_runner.Player(base, hold_home=hold_home) if change else base,
            rival,
        )

    h, y, *_ = games.verified(b, f, lambda: players(False))
    line, z, *_ = games.verified(b, f, lambda: players(True))
    row = {"key": g["key"], "base": y, "new": z, "lengths": [len(h), len(line)]}
    if line == h:
        return row
    t = next(i for i, (a, b) in enumerate(zip(h, line)) if a != b)
    v = reconstruct(private_setup(b, 0), 0, f, h[:t])
    old = tuple(h[t][1:3])
    actor = games.ev.web.player.actor
    route = second_runner.proposal(actor, v, old)
    if (
        (hold_home and second_runner.home_reply(v))
        or not route
        or line[t][:3] != [0, *route.move]
        or not second_runner.accept(second_runner.evaluate(actor, v, old, route))
    ):
        raise ValueError("unexplained divergence")
    return dict(row, ply=t, old=old, move=route.move)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--confirm",
        action="store_true",
        help="test the exploratory home defence on 187's separate confirmation batch",
    )
    a = p.parse_args()
    games.ev.web.setup()
    with a.archive.open() as src:
        cases = []
        for g in map(json.loads, src):
            if a.confirm:
                if g["key"][0] != "confirm":
                    raise ValueError("expected separate confirmation games")
                g = dict(g, first=g["key"][3], group="confirm")
            if selected(g, a.confirm):
                cases.append(g)
    print("selected", len(cases), flush=True)
    if cases:
        games.write(a.output, a.workers, partial(replay, hold_home=a.confirm), cases)
