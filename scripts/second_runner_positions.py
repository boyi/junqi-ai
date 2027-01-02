"""Resume 188's first blind HQ entries, discarding the fast player's continuation."""

import argparse
import json
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup
from junqi.search import flag_tempo
from junqi.search.advance140 import State
from scripts import flag_tempo_positions, save_trial
from scripts.flag_location_rows import games, swap
from scripts.flag_signal_rows import opportunity


def entries(path, reference, choices):
    with choices.open() as src:
        direct = {
            tuple(r["key"]): r["direct"] for r in map(json.loads, src) if "direct" in r
        }
    with reference.open() as src:
        for g, r in zip(
            flag_tempo_positions.positions(path), map(json.loads, src), strict=True
        ):
            if g["key"] != r["key"]:
                raise ValueError("wrong root")
            new = direct.pop(tuple(g["key"]), None)
            action = new or r["old"]
            if not r["idle"] or action[1] not in (1, 3):
                continue
            yield g, action, False
            if new:
                yield g, action, True
    if direct:
        raise ValueError("missing intervention")


def resume(job):
    g, action, flipped = job
    b = swap(g["board"]) if flipped else g["board"]
    f, h = g["key"][3], list(g["prefix"])
    env = Game(b, f)
    for event in h:
        if env.step(tuple(event[1:3])) != event:
            raise ValueError("different public history")
    if env.current_player() != 0 or env.is_terminal():
        raise ValueError("wrong turn")
    h.append(env.step(tuple(action)))
    result = {"key": g["key"], "flip": flipped, "outcome": h[-1][3]}
    if env.is_terminal():
        return result
    reply, _ = games.ev.web.player.step(private_setup(b, 1), 1, f, h, None)
    h.append(env.step(reply))
    if env.is_terminal():
        return result
    old, post = save_trial.incumbent().step(private_setup(b, 0), 0, f, h, None)
    return dict(result, board=b, prefix=h, old=old, idle=post == State())


def confirmation(path):
    # Only the prefix before the first opportunity, never the recorded action.
    with path.open() as src:
        for g in map(json.loads, src):
            if g["key"][0] != "confirm":
                raise ValueError("expected separate confirmation games")
            row = opportunity(g)
            if row:
                yield {
                    "key": g["key"],
                    "board": g["board"],
                    "prefix": g["events"][: len(row[0].history)],
                }


def fresh(g):
    player = flag_tempo.Player(save_trial.incumbent(), flag_tempo.load("."))
    move, post = player.step(
        private_setup(g["board"], 0), 0, g["key"][3], g["prefix"], None
    )
    if post != State() or move[1] not in (1, 3):
        return {"key": g["key"], "flip": False}
    return resume((g, move, False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("games", type=Path)
    p.add_argument("baseline", type=Path, nargs="?")
    p.add_argument("choices", type=Path, nargs="?")
    p.add_argument("output", type=Path)
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.confirm and not a.baseline and not a.choices:
        games.write(a.output, a.workers, fresh, confirmation(a.games))
    elif not a.confirm and a.baseline and a.choices:
        games.write(
            a.output, a.workers, resume, entries(a.games, a.baseline, a.choices)
        )
    else:
        p.error("supply either --confirm or both baseline and choices")
