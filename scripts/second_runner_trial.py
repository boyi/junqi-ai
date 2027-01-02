"""Score a committed change, restoring the opponent's state on the probe reply."""

import argparse
import json
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, rotate
from junqi.search import flag_tempo, second_runner
from junqi.search.advance140 import State
from scripts import save_trial
from scripts.flag_location_rows import games
from scripts.second_runner_screen import roots


def jobs(path, screen):
    with screen.open() as src:
        for r, s in zip(roots(path), map(json.loads, src), strict=True):
            if any(r[k] != s[k] for k in ("key", "flip", "old")):
                raise ValueError("wrong position")
            if "move" in s and second_runner.accept(s["pairs"]):
                yield r, s


def replay(r, move, seat, *, change):
    b, f, h = games.orient(r["board"], r["key"][3], r["prefix"], seat)
    env = Game(b, f)
    base = flag_tempo.Player(save_trial.incumbent(), flag_tempo.load("."))
    players = (
        second_runner.Player(base) if change else base,
        games.ev.web.player,
    )
    own = [private_setup(b, s) for s in (0, 1)]
    state = [None, None]
    raw = h[:-2]
    for event in raw:
        if env.step(tuple(event[1:3])) != event:
            raise ValueError("incompatible opening")
    while not env.is_terminal():
        side = env.current_player()
        m, state[side] = players[side ^ seat].step(own[side], side, f, raw, state[side])
        if len(raw) == len(h) - 2 and (side != seat or state[seat] != State()):
            raise ValueError("probe left a pending plan")
        if len(raw) == len(h) and (
            side != seat or rotate(m, seat) != move or state[seat] != State()
        ):
            raise ValueError("different reference or pending plan")
        raw.append(env.step(m))
        if len(raw) <= len(h) and raw[-1] != h[len(raw) - 1]:
            raise ValueError("changed probe or reply")
    _, _, line = games.orient(b, f, raw, seat)
    score = (env.get_rewards()[seat] + 1) / 2
    if (
        line[: len(h)] != r["prefix"]
        or games.ev.arena.result(r["board"], r["key"][3], line) != score
    ):
        raise ValueError("incorrect referee result")
    tail = line[len(h) :]
    if not tail or tail[0][:3] != [0, *move]:
        raise ValueError("missing action")
    return score, tail


def run(item):
    r, s = item
    result = dict(s)
    for name, m in (("base", s["old"]), ("new", s["move"])):
        left, right = (
            replay(r, tuple(m), seat, change=name == "new") for seat in (0, 1)
        )
        if left != right:
            raise ValueError("rotation changed play")
        result[name], result[name + "_line"] = left
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("cases", "screen", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    games.write(a.output, a.workers, run, jobs(a.cases, a.screen))
