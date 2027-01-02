"""Force the missed quiet reply as a stress test, never as an opponent win rate."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import pursuit_check
from scripts import prevent_games, prevent_scan, route_variants
from scripts import reexposure_games as games
from scripts.reexposure_audit import free


def continuation(player, own, first, prefix):
    """Compute the response once per information set, including its rotation."""
    x, plan = player.step(own, 0, first, prefix)
    y, post = player.step(own[::-1], 1, 1 - first, [reverse(e) for e in prefix])
    if (rotate(y, 1), post) != (x, plan):
        raise ValueError("continuation changed across seats")
    return x


def exercise(boards, f, h, player, move, chase):
    """Full ranks stay in the referee. An unavailable quiet reply is not replayed."""
    own = private_setup(boards[0], 0)
    reply = None
    for b in boards:
        env = Game(b, f)
        for e in h:
            if env.step(tuple(e[1:3])) != e:
                raise ValueError("incompatible replacement")
        if private_setup(b, 0) != own:
            raise ValueError("different defender layout")
        first = env.step(move)
        if first[3]:
            raise ValueError("expected a quiet defense")
        if env.is_terminal() or chase not in env.get_legal_actions():
            yield "blocked"
            continue
        second = env.step(chase)
        if second[3]:
            yield f"combat_{second[3]}"
            continue
        if env.is_terminal():
            yield "terminal"
            continue
        if reply is None:
            reply = continuation(player, own, f, h + [first, second])
        rank = env.get_global_state()[0][reply[0]]
        event = env.step(reply)
        if event[3] == 2 and 5 <= rank <= 8:
            yield "lost"
        elif not env.is_terminal() and free(
            env.get_global_state()[0], env.get_legal_actions()
        ):
            yield "exposed"
        else:
            yield "held"


def cases(source, rows):
    for g, row in zip(source, rows, strict=True):
        if [g["group"], g["game"], g["first"]] != row["key"] or g["score"] != row[
            "base"
        ]:
            raise ValueError("different control")
        if "changes" not in row:
            if row["score"] != g["score"]:
                raise ValueError("different score without a change")
            continue
        c = row["changes"][0]
        t, b, f = c["ply"], g["board"], g["first"]
        h = g["events"][:t]
        if g["events"][t][1:3] != c["old"] or row["suffix"][0][1:3] != c["new"]:
            raise ValueError("wrong divergence")
        if games.ev.arena.result(b, f, h + row["suffix"]) != row["score"]:
            raise ValueError("wrong finish")
        yield b, f, h, c, row["mode"]


def stress(case):
    b, f, h, c, mode = case
    v = reconstruct(private_setup(b, 0), 0, f, h)
    boards = [b, *route_variants.draws(v, 12, 18401)]
    base = prevent_games.incumbent()
    alt = pursuit_check.Player(base, games.ev.web.player, mode=mode)
    chase = tuple(c["chase"]) if c["chase"] is not None else None
    item = alt.proposal(v, tuple(c["old"]))
    if not item or item.chase != chase or item.new != tuple(c["new"]):
        raise ValueError("chase was not selected from public evidence")
    result = Counter()
    for name, player in (("old", base), ("new", alt)):
        if chase is None:
            from scripts.cost_shadow import grade

            for i, army in enumerate(boards):
                referee = Game(army, f)
                for e in h:
                    if referee.step(tuple(e[1:3])) != e:
                        raise ValueError("different public prefix")
                _, risk = grade(referee, tuple(c[name]))
                kind = "sample" if i else "original"
                result[f"{kind}_{name}_direct"] += 1
                result[f"{kind}_{name}_direct_risk"] += int(risk)
            continue
        outcomes = exercise(boards, f, h, player, tuple(c[name]), chase)
        for i, outcome in enumerate(outcomes):
            kind = "sample" if i else "original"
            result[f"{kind}_{name}_{outcome}"] += 1
    return dict(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--previous", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with args.trial.open() as src:
        tasks = list(
            cases(
                prevent_scan.source(args.control, args.previous), map(json.loads, src)
            )
        )
    games.write(args.output, args.workers, stress, tasks)
    totals = Counter()
    with args.output.open() as src:
        for row in map(json.loads, src):
            totals.update(row)
    print(len(tasks), dict(totals))
