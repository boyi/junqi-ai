"""Replay all 146 camp interventions against fast and searched responses."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models import rival
from junqi.search import rival_save as guard
from scripts import screen_eval as trial
from scripts.branch_rail import after
from scripts.check_draws import choose
from scripts.rival_report import earlier

ev = trial.ev


def challenge(b, f, h):
    # Response generation is a referee task. Opponents see their own army.
    results = []
    for seat in (0, 1):
        army = [-x for x in b[::-1]] if seat else b
        hist = list(map(reverse, h)) if seat else h
        v = reconstruct(private_setup(army, 1 - seat), 1 - seat, f ^ seat, hist)
        results.append(rotate(choose(ev.web.player.actor, v), 1))
    if results[0] != results[1]:
        raise ValueError("reply changed across seats")
    return results[0]


def forecast(actor, net, v, m, strikes):
    _, actions, joint = guard.distribution(actor, net, v, m)
    p = joint.sum(1)
    if not strikes <= set(actions):
        raise ValueError("impossible strike")
    return sum(float(p[actions.index(a)]) for a in strikes), actions[int(p.argmax())]


def cases(jobs, report):
    with report.open() as f:
        for job, r in zip(jobs, map(json.loads, f), strict=True):
            group, i, b, first, h, _ = job
            if (group, i) != (r["group"], r["game"]):
                raise ValueError("misaligned screen")
            if "screen" not in r:
                continue
            t = r["at"]
            old, new = h[t:], r["suffix"]
            hit = trial.find(ev.web.player.actor, private_setup(b, 0), first, h)
            if (
                not hit
                or hit[0] != t
                or json.loads(json.dumps(asdict(hit[1]))) != r["screen"]
                or tuple(new[0][1:3]) != hit[1].move
            ):
                raise ValueError("wrong fork")
            yield group, i, b, first, h[:t], old, new, r["screen"]["paths"]


def run(folder, source, report, fast, output):
    ev.web.setup()
    nets = {"earlier": earlier(), "context": rival.load(folder, "context")}
    rows = []
    with output.open("x") as out:
        for g, i, b, f, h, old, new, paths in cases(trial.sample(source, fast), report):
            v = reconstruct(private_setup(b, 0), 0, f, h)
            strikes = {(h[-1][2], x) for x, _ in paths}
            for j, line in enumerate((old, new)):
                m = tuple(line[0][1:3])
                guesses = {
                    k: forecast(ev.web.player.actor, net, v, m, strikes)
                    for k, net in nets.items()
                }
                prefix = after(b, f, h, m)
                if prefix[-1] != line[0]:
                    raise ValueError("wrong quiet move")
                a = challenge(b, f, prefix)
                after(b, f, prefix, a)
                actual = tuple(line[1][1:3])
                if not fast and a != actual:
                    raise ValueError("wrong reference response")
                r = {
                    "group": g,
                    "game": i,
                    "camp": j,
                    "ref": actual,
                    "search": a,
                    "strike_ref": actual in strikes,
                    "strike": a in strikes,
                    "nets": guesses,
                }
                rows.append(r)
                print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
    for camp in (0, 1):
        subset = [r for r in rows if r["camp"] == camp]
        if not subset:
            raise ValueError("no examples")
        n = len(subset)
        print("camp", camp, n, Counter((r["strike_ref"], r["strike"]) for r in subset))
        for k in nets:
            p = [r["nets"][k][0] for r in subset]
            print(
                k,
                round(sum(p) / n, 4),
                round(
                    sum((r["strike"] - q) ** 2 for r, q in zip(subset, p, strict=True))
                    / n,
                    5,
                ),
                sum(r["search"] == r["nets"][k][1] for r in subset),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("folder", "source", "report", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--fast", nargs=2)
    run(**vars(p.parse_args()))
