"""Replay 188 continuations from before each probe with 190 as the only change."""

import argparse
import json
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, rotate
from junqi.models.flag_signal import draws
from junqi.search import flag_tempo, route_attack, secured_attack
from junqi.search.advance140 import State
from scripts import route_check, save_trial, second_runner_report, second_runner_trial
from scripts.branch_audit import unchanged
from scripts.flag_location_rows import games


def jobs(paths):
    for cases, screen, results in paths:
        with results.open() as src:
            roots = second_runner_trial.jobs(cases, screen)
            for (r, s), t in zip(roots, map(json.loads, src), strict=True):
                second_runner_report.check(r, s, t)
                yield r, t


def baseline():
    return flag_tempo.Player(save_trial.incumbent(), flag_tempo.load("."))


def replay(b, f, h, seat, change):
    board, first, raw = games.orient(b, f, list(h), seat)
    env = Game(board, first)
    for event in raw:
        if env.step(tuple(event[1:3])) != event:
            raise ValueError("incompatible prefix")
    player = baseline()
    players = (secured_attack.Player(player) if change else player, games.ev.web.player)
    own = [private_setup(board, s) for s in (0, 1)]
    pending = [None, None]
    hit = None
    while not env.is_terminal():
        side = env.current_player()
        m, pending[side] = players[side ^ seat].step(
            own[side], side, first, raw, pending[side]
        )
        if (
            side == seat
            and hit is None
            and isinstance(pending[side], route_attack.Proof)
        ):
            hit = (len(raw), pending[side])
        raw.append(env.step(m))
    _, _, line = games.orient(board, first, raw, seat)
    score = (env.get_rewards()[seat] + 1) / 2
    if line[: len(h)] != h or games.ev.arena.result(b, f, line) != score:
        raise ValueError("referee disagreement")
    return line, score, hit


def check_worlds(army, f, h, proof):
    v = proof.root
    for b in (army, *draws(v, 4, 19001)):
        for args in unchanged(v, b, f, h):
            m, post = secured_attack.Player(baseline()).step(*args, State())
            if rotate(m, args[1]) != proof.move(v) or post != proof:
                raise ValueError("seat or private ranks changed the plan")


def run(job):
    r, t = job
    b, f = r["board"], r["key"][3]
    prefix = r["prefix"][:-2]
    expected = r["prefix"] + t["base_line"]
    control, candidate = None, None
    for change in (False, True):
        left, right = (replay(b, f, prefix, seat, change) for seat in (0, 1))
        if left != right:
            raise ValueError("rotation changed decisions, proof or score")
        if change:
            candidate = left
        else:
            control = left
    h, y, original = control
    line, z, hit = candidate
    if h != expected or t["base"] != y:
        raise ValueError("different 188 reference")
    result = {
        "key": r["key"],
        "flip": r["flip"],
        "before": y,
        "after": z,
        "lengths": [len(h), len(line)],
    }
    # An inherited one-defender plan belongs to both versions.
    if hit is None or hit == original:
        if h != line:
            raise ValueError("unexplained change")
        return result
    k, p = hit
    if h[:k] != line[:k] or z != 1 or len(line) > k + 2 * p.depth - 1:
        raise ValueError("unconverted proof")
    check_worlds(b, f, line[:k], p)
    return dict(
        result,
        ply=k,
        old=h[k][1:3],
        move=line[k][1:3],
        depth=p.depth,
        counts=dict(route_check.verify(p)),
        tail=line[k:],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", nargs=3, action="append", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    games.write(args.output, args.workers, run, jobs(args.batch))
