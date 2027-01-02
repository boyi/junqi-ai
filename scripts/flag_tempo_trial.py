"""Referee only. Compare direct entry and 184 under the same observed prefix."""

import argparse
import json
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, rotate
from scripts import flag_tempo_screen as screen
from scripts import save_trial
from scripts.flag_location_rows import games, swap


def finish(board, first, prefix, move, seat):
    b, f, h = games.orient(board, first, prefix, seat)
    game = Game(b, f)
    for event in h:
        if game.step(tuple(event[1:3])) != event:
            raise ValueError("incompatible archived history")
    if game.is_terminal() or game.current_player() != seat:
        raise ValueError("wrong starting position")
    # Neither side has a pending plan from the fast actor. The reference
    # search proved that the chosen action leaves an empty plan as well.
    players = (save_trial.incumbent(), games.ev.web.player)
    own = [private_setup(b, s) for s in (0, 1)]
    state = [None, None]
    raw = list(h)
    raw.append(game.step(rotate(move, seat)))
    while not game.is_terminal():
        s = game.current_player()
        action, state[s] = players[s ^ seat].step(own[s], s, f, raw, state[s])
        raw.append(game.step(action))
    _, _, line = games.orient(b, f, raw, seat)
    value = (game.get_rewards()[seat] + 1) / 2
    if (
        line[: len(prefix)] != prefix
        or games.ev.arena.result(board, first, line) != value
    ):
        raise ValueError("wrong referee score")
    return value, line[len(prefix) :]


def run(job):
    g, r, new, swapped = job
    b = swap(g["board"]) if swapped else g["board"]
    f, h = g["key"][3], g["prefix"]
    result = {"key": g["key"], "swapped": swapped, "new": new}
    for label, action in (("old", r["old"]), ("probe", new)):
        a, z = (finish(b, f, h, tuple(action), s) for s in (0, 1))
        if a != z:
            raise ValueError("rotation changed continuation")
        result[label], result[label + "_line"] = a
    result["hit"] = b[new[1]] == -12
    if result["hit"] and (result["probe"] != 1 or len(result["probe_line"]) != 1):
        raise ValueError("failed to take the flag")
    return result


def jobs(path, reference, choices):
    items = screen.inputs(path, reference)
    primary, ablation = [], []
    with choices.open() as src:
        for (g, row), r in zip(items, map(json.loads, src), strict=True):
            if (
                any(r[k] != val for k, val in row.items())
                or len(g["prefix"]) != r["ply"]
            ):
                raise ValueError("mismatched decision")
            proposals = set()
            for name in ("direct", "rollout"):
                if name in r:
                    proposals.add(tuple(r[name]))
            if r.get("switch") and max(r["layout"], r["replies"]) > 0.5:
                proposals.add(tuple(r["switch"]))
            for m in sorted(proposals):
                target = (
                    primary
                    if list(m) in (r.get("direct"), r.get("rollout"))
                    else ablation
                )
                for swapped in (False, True):
                    target.append((g, r, m, swapped))
    return primary + ablation


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("games", "baseline", "choices", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    batch = jobs(a.games, a.baseline, a.choices)
    print(len(batch), flush=True)
    games.write(a.output, a.workers, run, batch)
