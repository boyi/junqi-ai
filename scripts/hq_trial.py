"""Replay unchanged prefixes, then play both agents from their own masked views."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import probabilities
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence, combat
from junqi.search.paired_reply import check
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.hq_fit import MODES, estimate, select
from scripts.hq_model import compare, evidence
from scripts.hq_rows import contexts
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.teach_probe import best
from scripts.window_audit import worlds


def setup(path, weights, modes):
    global actor, model, strategies
    torch.set_num_threads(1)
    actor = load_actor(path)
    model = json.loads(weights.read_text())
    strategies = modes


def decide(actor, v, model, old, o, mode):
    """Optional stress test of a diversion into a potentially losing contact."""
    guarded = mode == "guard"
    values = estimate(model, o, "fit" if guarded else mode)
    margin = model["margin"]
    m = select(old, o, values, margin)
    i, j = m
    if guarded and m != old and j not in (1, 3) and v.board[j] == -13:
        ev = Evidence(v.history, stable_sampling=True)
        rows, _ = evidence(actor, v, ev)
        rank = rows[ev.at[j]]
        risk = sum(p for r, p in enumerate(rank, 1) if combat(v.board[i], r) == 2)
        # A lost attacker with no capture can cost at most one game point.
        # Stress the learned margin, without claiming this cost is unbiased.
        m = select(old, o, values, max(risk, margin))
    return m, values


def policy(v, old, o, mode):
    move, values = decide(actor, v, model, old, o, mode)
    if move == old:
        return None
    base = probabilities(actor, v)
    if best(v, base) != old:
        raise ValueError("cannot reproduce move")
    seen = []
    for h, b in worlds(v, 900101 + len(v.history)):
        u = Simulation(b, v.history).decision()
        if (
            u != v
            or probabilities(actor, u) != base
            or compare(actor, u, old) != o
            or decide(actor, u, model, old, o, mode) != (move, values)
        ):
            raise ValueError("hidden substitution changed observation or proposals")
        seen.append(h)
    if seen != [1, 3]:
        raise ValueError("need both feasible flags")
    return {
        "t": len(v.history),
        "old": old,
        "move": move,
        "attack": o.attack,
        "values": values,
    }


def play(board, v, start, mode):
    changes = [start]
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("changed prefix")
    sim.move(start["move"])
    while not sim.game.is_terminal():
        u = sim.decision()
        check(u)
        m = choose(actor, u)
        if sim.game.current_player() == 0:
            o = compare(actor, u, m)
            if o is not None:
                change = policy(u, m, o, mode)
                if change:
                    changes.append(change)
                    m = change["move"]
        sim.move(m)
    line = {"score": (1 + sim.game.get_rewards()[0]) / 2, "events": sim.prefix}
    replay_line(board, v, start["move"], line)
    return changes, line


def contest(row):
    games = []
    done = set()
    for f, t, p, v, old in contexts(row):
        if choose(actor, v) != old:
            raise ValueError(f"061 control mismatch at {t}")
        o = compare(actor, v, old)
        if o is None:
            continue
        for mode in strategies:
            key = (f, p, mode)
            if key in done:
                continue
            change = policy(v, old, o, mode)
            if change is None:
                continue
            done.add(key)
            r = row["pair"][f]
            b = r["initial"]
            changes, line = play([-x for x in reversed(b)] if p else b, v, change, mode)
            games.append(
                {
                    "first": f,
                    "side": p,
                    "mode": mode,
                    "base": score(r, p),
                    "changes": changes,
                    "line": line,
                }
            )
    return {"key": row["key"], "games": games}


def scores(row, out, mode):
    pts = [score(r, p) for p in (0, 1) for r in row["pair"]]
    for g in out["games"]:
        if g["mode"] == mode:
            pts[g["side"] * 2 + g["first"]] = g["line"]["score"]
    return pts


def run(base, weights, source, target, workers, modes, verify):
    reports = {k: [] for k in modes}
    reference = records(target) if verify else None
    if not verify:
        target.touch(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, weights, modes)
    ) as pool:
        rows = list(inputs(source))
        for r, result in zip(rows, pool.map(contest, rows), strict=True):
            if verify:
                if json.loads(json.dumps(result)) != next(reference):
                    raise ValueError("replay mismatch")
            else:
                append(target, [result])
            for mode, points in reports.items():
                points.append(scores(r, result, mode))
    if verify and list(reference):
        raise ValueError("extra output")
    for mode, games in reports.items():
        print(mode, summary(games))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "weights", "source", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=(*MODES, "guard"), default=MODES)
    run(**vars(parser.parse_args()))
