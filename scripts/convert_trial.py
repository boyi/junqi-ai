"""Crossed conversion experiment. Only the referee holds the recorded setups."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.envs.game import BASES, Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.search import protected
from junqi.search.conversion import forecasts, pick, refine
from junqi.search.paired_reply import check
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.hq_trial import scores
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.teach_probe import best
from scripts.window_audit import worlds

MODES = ("convert", "strict", "cautious")
PROTECTED = ("secure", "press")


def forecasts_for(v, old, guarded):
    return (protected.reports if guarded else forecasts)(actor, v, old)


def contexts(r):
    memories = [Memory(private_setup(r["initial"], p), p, r["first"]) for p in (0, 1)]
    for event in r["events"]:
        p = event[0]
        mem = memories[p]
        # Other cases cannot change the deterministic control's choice.
        if not event[3] and sum(x < 0 for x in mem.board) <= 7:
            v = mem.decision()
            if any(
                v.moved[j] and v.board[j] < 0 and j not in BASES for _, j in v.actions
            ):
                yield p, v, rotate(event[1:3], p)
        for m in memories:
            m.push(event)


def setup(base):
    global actor
    torch.set_num_threads(1)
    actor = load_actor(base)


def change(v, old, rows, mode):
    if mode in PROTECTED:
        select, adjust = protected.select, protected.refine
        options = {"press": mode == "press"}
    elif mode in MODES:
        select, adjust = pick, refine
        options = {"strict": mode == "strict", "cautious": mode == "cautious"}
    else:
        raise ValueError("unknown conversion mode")
    new = select(old, rows, **options)
    if new == old:
        return None
    base = probabilities(actor, v)
    action = adjust(actor, v, base, **options)
    if best(v, base) != old or best(v, action) != new:
        raise ValueError("strategy mismatch")
    count = 0
    for _, b in worlds(v, 910015 + len(v.history)):
        u = Simulation(b, v.history).decision()
        if (
            u != v
            or probabilities(actor, u) != base
            or adjust(actor, u, base, **options) != action
        ):
            raise ValueError("hidden substitution changed decision")
        count += 1
    if count != 2:
        raise ValueError("missing alternate armies")
    stats = next(pair for pair in rows if pair[0].move == new)
    return {"old": old, "move": new, "t": len(v.history), "batches": stats}


def finish(b, v, start, mode):
    sim = Simulation(b, v.history)
    if sim.decision() != v:
        raise ValueError("wrong private prefix")
    changes = [start]
    sim.move(start["move"])
    while not sim.game.is_terminal():
        u = sim.decision()
        check(u)
        m = choose(actor, u)
        if sim.game.current_player() == 0:
            item = change(u, m, forecasts_for(u, m, mode in PROTECTED), mode)
            if item:
                changes.append(item)
                m = item["move"]
        sim.move(m)
    line = {"score": (1 + sim.game.get_rewards()[0]) / 2, "events": sim.prefix}
    replay_line(b, v, start["move"], line)
    return changes, line


def contest(row, *, modes=MODES):
    if modes not in (MODES, PROTECTED):
        raise ValueError("inconsistent mode group")
    games = []
    for f, r in enumerate(row["pair"]):
        done = set()
        for p, v, logged in contexts(r):
            if all((p, m) in done for m in modes):
                continue
            old = choose(actor, v)
            if old != logged:
                raise ValueError("frozen control changed")
            proposals = forecasts_for(v, old, modes == PROTECTED)
            for mode in modes:
                if (p, mode) in done:
                    continue
                start = change(v, old, proposals, mode)
                if not start:
                    continue
                done.add((p, mode))
                b = r["initial"]
                changes, line = finish(
                    [-z for z in reversed(b)] if p else b, v, start, mode
                )
                games.append(
                    {
                        "mode": mode,
                        "first": f,
                        "side": p,
                        "base": score(r, p),
                        "changes": changes,
                        "line": line,
                    }
                )
    result = {"key": row["key"], "games": games}
    if modes == PROTECTED:
        result["policy"] = "092"
    return result


def report(rows, outputs, modes=MODES):
    for mode in modes:
        points = []
        changes = blocked = saved = 0
        for r, out in zip(rows, outputs, strict=True):
            if r["key"] != out["key"]:
                raise ValueError("wrong layout")
            points.append(scores(r, out, mode))
            for g in out["games"]:
                if g["mode"] != mode:
                    continue
                changes += 1
                events = g["line"]["events"]
                blocked += len(events) == 1 and g["line"]["score"] == 1
                if g["base"] == g["line"]["score"] == 1:
                    original = r["pair"][g["first"]]["events"]
                    saved += len(original) - g["changes"][0]["t"] - len(events)
        print(
            mode,
            summary(points),
            {"changes": changes, "blocked": blocked, "saved_plies_in_wins": saved},
        )


def run(base, sources, target, workers, verify, guarded=False):
    from functools import partial

    modes = PROTECTED if guarded else MODES
    if not verify:
        target.touch(exist_ok=False)
    rows = [row for path in sources for row in inputs(path)]
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(base,)) as pool:
        played = pool.map(partial(contest, modes=modes), rows)
        if verify:
            for a, b in zip(played, records(target), strict=True):
                if json.loads(json.dumps(a)) != b:
                    raise ValueError("different game")
        else:
            for out in played:
                append(target, [out])
    report(rows, list(records(target)), modes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("target", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--guarded", action="store_true", help="run both 092 variants")
    run(**vars(parser.parse_args()))
