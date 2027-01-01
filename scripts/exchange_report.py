"""Evaluate two retreat orders and a once-only veto, with all controls included."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from scripts import exchange_eval as trial
from scripts.replan_eval import summary


def verify(game, row, reach):
    h, f, b = game["events"], game["first"], game["board"]
    if (game["group"], game["game"], game["score"]) != (
        row["group"],
        row["game"],
        row["base"],
    ):
        raise ValueError("wrong control")
    if "at" not in row:
        if row["score"] != row["base"]:
            raise ValueError("changed score without deviation")
        return None
    t = row["at"]
    own = private_setup(b, 0)
    base = trial.ev.web.player
    q = trial.audit(base, own, f, h[:t], tuple(h[t][1:3]), reach)
    suffix = row["suffix"]
    if (
        json.loads(json.dumps(asdict(q))) != row["offer"]
        or suffix[0][1:3] != list(q.move)
        or row["outcome"] != h[t][3]
        or trial.ev.arena.result(b, f, h[:t] + suffix) != row["score"]
    ):
        raise ValueError("wrong continuation")
    # At an intervention both 140 states must be blank. A veto consumes
    # this sole opportunity, so further play is exactly the 140 control.
    cost = trial.exchange.cost(reconstruct(own, 0, f, h[:t]), q)
    player = trial.exchange.player(base, reach=reach, protect=True)
    for side in (0, 1):
        setup = own[::-1] if side else own
        events = list(map(trial.reverse, h[:t])) if side else h[:t]
        m, s = player.step(setup, side, f ^ side, events, None)
        if (
            rotate(m, side) != (q.old if cost else q.move)
            or not s.used
            or (s.plan is None) != bool(cost)
            or s.base != trial.exchange.active.State()
        ):
            raise ValueError("incorrect decision or plan")
    return cost


def report(rows, protected):
    points = [
        r["score"] if not protected or not reason else r["base"] for r, reason in rows
    ]
    n = sum("at" in r and (not protected or not reason) for r, reason in rows)
    print(
        "protected",
        protected,
        "moves",
        n,
        "wdl",
        [points.count(x) for x in (1, 0.5, 0)],
        summary(points, [r["base"] for r, _ in rows], 4),
    )
    return points


@torch.no_grad()
def run(paths, short, reach, fresh):
    trial.ev.web.setup()
    modes = ([], [])
    with short.open() as a, reach.open() as b:
        for g, x, y in zip(
            trial.source(paths, fresh),
            map(json.loads, a),
            map(json.loads, b),
            strict=True,
        ):
            if x.get("at") != y.get("at") or (
                x.get("offer") == y.get("offer") and x != y
            ):
                raise ValueError("retreat order changed unrelated play")
            for index, r in enumerate((x, y)):
                reason = verify(g, r, bool(index))
                modes[index].append((r, reason))
                if "at" in r and r["score"] != r["base"]:
                    print(
                        index,
                        r["group"],
                        r["game"],
                        r["base"],
                        r["score"],
                        r["outcome"],
                        reason,
                        flush=True,
                    )
    for i, rows in enumerate(modes):
        print(
            "reach",
            bool(i),
            "screened",
            sum("start" in r for r, _ in rows),
            "cost",
            Counter(k for r, k in rows if "at" in r),
        )
        report(rows, False)
        report(rows, True)
    print(
        "order differs",
        sum(
            x.get("offer") != y.get("offer")
            for (x, _), (y, _) in zip(*modes, strict=True)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("short", type=Path)
    p.add_argument("reach", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--fresh", action="store_true")
    mode.add_argument(
        "--fallback", dest="fresh", action="store_const", const="fallback"
    )
    run(**vars(p.parse_args()))
