"""Remove the follow-up from exactly the same first move in the same game."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, rotate
from scripts import active_check as check
from scripts import outlast_eval as trial
from scripts.replan_eval import summary

ev = trial.ev


def divergence(b, first, line, plan, seat):
    # The candidate intervenes only when the base state before and after
    # the old move is empty. If no follow-up changes, both arms reconverge.
    own = private_setup(b, 0)
    events = list(map(reverse, line)) if seat else line
    state = None
    for t, move in plan[1:]:
        m, state = ev.web.player.step(
            own[::-1] if seat else own, seat, first ^ seat, events[:t], state
        )
        if rotate(m, seat) != tuple(move):
            return t
    return None


def compare(item):
    game, r = item
    b, first, h = game["board"], game["first"], game["events"]
    result = {"group": game["group"], "game": game["game"], "base": game["score"]}
    if any(r[k] != v for k, v in result.items()):
        raise ValueError("mixed controls")
    if "at" not in r:
        return result
    t, plan = r["at"], r["plan"]
    line = h[:t] + r["suffix"]
    if ev.arena.result(b, first, line) != r["score"] or plan != [
        [k, line[k][1:3]]
        for k in range(t, min(len(line), t + (6 if r["offer"]["extra"] else 4)), 2)
    ]:
        raise ValueError("incorrect plan")
    cut = divergence(b, first, line, plan, 0)
    if cut != divergence(b, first, line, plan, 1):
        raise ValueError("different follow-up in second seat")
    one, y = line, r["score"]
    if cut is not None:
        prefix = line[: t + 1]
        args = ev.web.player, b, first
        one, y = ev.arena.play(*args, 0, prefix=prefix)
        if (
            ev.arena.play(*args, 1, prefix=prefix) != (one, y)
            or line[:cut] != one[:cut]
            or line[cut] == one[cut]
            or ev.arena.result(b, first, one) != y
        ):
            raise ValueError("wrong ablation")
        result.update(cut=cut, suffix=one[t:])
    movers = ev.mobility(private_setup(b, 0), first, one, t)
    result.update(
        at=t,
        first=y,
        full=r["score"],
        depleted=check.depleted(movers, one[t:], y),
        movers=movers,
    )
    return result


def report(rows):
    base = [r["base"] for r in rows]
    one = [r.get("first", r["base"]) for r in rows]
    full = [r.get("full", r["base"]) for r in rows]
    print(
        "games, follow-up changes, depleted",
        len(rows),
        sum("cut" in r for r in rows),
        sum(r.get("depleted", False) for r in rows),
    )
    print("one vs base", summary(one, base, 4))
    print("full vs one", summary(full, one, 4))


def run(source, pairs, output, workers):
    rows = []
    with (
        source.open() as a,
        pairs.open() as b,
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        jobs = zip(map(json.loads, a), map(json.loads, b), strict=True)
        for r in pool.map(compare, jobs):
            rows.append(r)
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
    report(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("source", "pairs", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
