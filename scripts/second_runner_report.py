"""Recount paired decisions and test sampling stability without changing any choices."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.models.flag_signal import draws
from junqi.search import flag_tempo, matched, second_runner
from junqi.search.advance140 import State
from junqi.search.tree import Simulation
from junqi.training.branches import finish
from scripts import save_trial
from scripts.branch_audit import unchanged
from scripts.flag_location_rows import games
from scripts.second_runner_trial import jobs


def check(r, s, t):
    if any(s[name] != t[name] for name in s):
        raise ValueError("different decision")
    for name, m in (("base", s["old"]), ("new", s["move"])):
        tail = t[name + "_line"]
        if not tail or tail[0][:3] != [0, *m]:
            raise ValueError("wrong first move")
        value = games.ev.arena.result(r["board"], r["key"][3], r["prefix"] + tail)
        if t[name] != value:
            raise ValueError("incorrect continuation score")
    return t["new"] - t["base"]


def repeat(r, s):
    # A separate diagnostic, never a second round of action selection.
    v = reconstruct(private_setup(r["board"], 0), 0, r["key"][3], r["prefix"])
    other = draws(v, 32, 18904)
    pairs = matched.fast(
        games.ev.web.player.actor, v, tuple(s["old"]), tuple(s["move"]), other
    )
    # Only after both full games were scored, replay the fixed actions
    # with the fast policy on that very same referee setup. Simulation
    # reconstructs each side's private observation before every decision.
    replay = matched.fast(
        games.ev.web.player.actor, v, tuple(s["old"]), tuple(s["move"]), [r["board"]]
    )
    return matched.gain(pairs), sum(b < a for a, b in pairs), replay[0]


def handoff(r, t, v):
    """Postmortem only. Let the rollout policy finish increasingly long prefixes."""
    sims = []
    depths = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    for depth in depths:
        for key in ("base_line", "new_line"):
            sim = Simulation(r["board"], v.history)
            for event in t[key][:depth]:
                sim.move(rotate(event[1:3], event[0]))
                if sim.prefix[-1] != tuple(event):
                    raise ValueError("wrong handoff position")
            sims.append(sim)
    scores = finish(games.ev.web.player.actor, sims)
    return dict(zip(depths, zip(scores[::2], scores[1::2], strict=True), strict=True))


def delivered(line):
    """Did this exact runner eventually capture the flag, even after a detour?"""
    cell = line[0][1]
    for side, i, j, result, *_ in line:
        if side:
            if j == cell and result in (1, 3):
                return False
        elif i == cell:
            if result == 4:
                return True
            if result in (2, 3):
                return False
            cell = j
    return False


def guard_action(r, s, v):
    """The one-shot veto can only select one of the two scored continuations."""
    base = flag_tempo.Player(save_trial.incumbent(), flag_tempo.load("."))
    player = second_runner.Player(base, hold_home=True)
    expected = tuple(s["old" if second_runner.home_reply(v) else "move"])
    for army in (r["board"], *draws(v, 1, 18905)):
        for args in unchanged(v, army, r["key"][3], r["prefix"]):
            m, post = player.step(*args, State())
            if rotate(m, args[1]) != expected or post != State():
                raise ValueError("wrong guarded decision")


def report(cases, screen, results, *, recheck=False):
    if recheck:
        games.ev.web.setup()
    totals = {False: Counter(), True: Counter()}
    with cases.open() as src:
        for r in map(json.loads, src):
            counts = totals[r["flip"]]
            if "outcome" not in r:
                counts["declined"] += 1
                continue
            counts["probes"] += 1
            counts["hits"] += int(r["outcome"] == 4)
            counts["reply"] += int("old" in r)
            counts["idle"] += int(r.get("idle", False))
    with screen.open() as src:
        for s in map(json.loads, src):
            counts = totals[s["flip"]]
            counts["screened"] += 1
            counts["faster"] += int("move" in s)
    with results.open() as src:
        for (r, s), t in zip(jobs(cases, screen), map(json.loads, src), strict=True):
            delta = check(r, s, t)
            counts = totals[r["flip"]]
            counts["changed"] += 1
            counts["delivered"] += int(delivered(t["new_line"]))
            v = reconstruct(private_setup(r["board"], 0), 0, r["key"][3], r["prefix"])
            # Exploratory split after noticing a missed invasion. This
            # is not a selection criterion and must never filter the runs.
            if second_runner.home_reply(v):
                counts["home"] += 1
                counts["home_delta"] += delta
            if second_runner.certain_takers(v, tuple(s["move"])):
                counts["can_remove"] += 1
                counts["can_remove_delta"] += delta
                if second_runner.certain_takers(v, tuple(s["old"])):
                    counts["both"] += 1
            counts["points"] += delta
            counts["improved" if delta > 0 else "worse" if delta < 0 else "same"] += 1
            if recheck:
                guard_action(r, s, v)
                gain, declines, fast = repeat(r, s)
                predicted = fast[1] - fast[0]
                counts["fast_points"] += predicted
                counts["different_delta"] += int(predicted != delta)
                counts["positive"] += int(gain > 0)
                counts["stable"] += int(gain > 0 and not declines)
                print(r["key"], r["flip"], delta, gain, declines, fast)
                if delta != predicted:
                    print("handoff", handoff(r, t, v))
    for flipped, counts in totals.items():
        if counts["idle"] != counts["screened"]:
            raise ValueError("wrong number of positions")
        print("swapped" if flipped else "original", dict(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("cases", "screen", "results"):
        p.add_argument(name, type=Path)
    p.add_argument("--recheck", action="store_true")
    a = p.parse_args()
    report(a.cases, a.screen, a.results, recheck=a.recheck)
