"""Incremental replay of the stricter 093 variant, from verified 093 transcripts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import rotate
from junqi.search.held import allowed
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts import convert_trial as trial
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.search_labels import replay_line


def recheck(r, g):
    """Reuse an identical line until a veto. After it, never reuse any future move."""
    p, mode = g["side"], g["mode"]
    b = r["initial"]
    if p:
        b = [-z for z in b[::-1]]
    t = g["changes"][0]["t"]
    v = decision(r, t)
    sim = Simulation(b, v.history)
    proposed = {z["t"]: z for z in g["changes"]}
    changes = []
    for k, event in enumerate(g["line"]["events"], t):
        if k in proposed:
            z = proposed[k]
            if event[0] or event[1:3] != z["move"]:
                raise ValueError("invalid change")
            if not allowed(sim.decision(), tuple(z["move"]), z["estimate"]):
                break
            changes.append(z)
        sim.move(rotate(event[1:3], event[0]))
        if list(sim.prefix[-1]) != event:
            raise ValueError("invalid event")
    else:
        if len(changes) != len(g["changes"]) or not sim.game.is_terminal():
            raise ValueError("truncated reference")
        return g

    while not sim.game.is_terminal():
        u = sim.decision()
        m = choose(trial.actor, u)
        if sim.game.current_player() == 0:
            rows = trial.forecasts_for(u, m, mode)
            action, detail = rows[mode]
            if action != m and allowed(u, action, detail):
                changes.append(trial.change(u, m, rows, mode))
                m = action
        sim.move(m)
    if not changes:
        if (1 + sim.game.get_rewards()[0]) / 2 != g["base"]:
            raise ValueError("control mismatch")
        return None
    start = changes[0]["t"]
    # A veto of the first proposal can delay the first divergence.
    line = {
        "score": (1 + sim.game.get_rewards()[0]) / 2,
        "events": sim.prefix[start - t :],
    }
    replay_line(b, decision(r, start), changes[0]["move"], line)
    return {**g, "changes": changes, "line": line}


def compare(job):
    row, original = job
    if row["key"] != original["key"] or original.get("policy") != "093":
        raise ValueError("expected 093 reference")
    games = []
    for g in original["games"]:
        if g["mode"] not in trial.AFTER:
            raise ValueError("incorrect policy")
        checked = recheck(row["pair"][g["first"]], g)
        if checked is not None:
            games.append(checked)
    return {"key": row["key"], "games": games, "policy": "093", "held": True}


def run(base, source, reference, target, values, workers, verify):
    rows = list(inputs(source))
    if not verify:
        target.touch(exist_ok=False)
    jobs = zip(rows, records(reference), strict=True)
    with ProcessPoolExecutor(
        workers, initializer=trial.setup, initargs=(base, values)
    ) as pool:
        played = pool.map(compare, jobs)
        if verify:
            for a, b in zip(played, records(target), strict=True):
                if json.loads(json.dumps(a)) != b:
                    raise ValueError("different game")
        else:
            for out in played:
                append(target, [out])
    trial.report(rows, list(records(target)), trial.AFTER)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "source", "reference", "target"):
        p.add_argument(k, type=Path)
    p.add_argument("--values", required=True, type=Path, nargs=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    run(**vars(p.parse_args()))
