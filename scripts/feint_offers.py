"""Measure the receiver on alternate landings without using its view in selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import CAMPS, Memory, private_setup, rotate
from junqi.models.feint import encode
from junqi.search.feint import candidate, options, targets
from junqi.search.tree import Simulation
from junqi.training.storage import append
from scripts import arsenal_games as agent
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.contact_trial import reference
from scripts.feint_rows import results, teacher


def observe(v, board, m, events):
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("wrong viewpoint")
    sim.move(m)
    if sim.game.is_terminal():
        return
    u = sim.decision()
    bomb, senior = teacher(agent.actor, u)
    if events is None:
        reply = choose(agent.actor, u)
    else:
        reply = rotate(events[1][1:3], 1)
    sim.move(reply)
    # Only play a third ply if an immediate counter changes the loss label.
    e = sim.prefix[1]
    if e[2] == m[1] and e[3] == 1 and not sim.game.is_terminal():
        move = (
            choose(agent.actor, sim.decision())
            if events is None
            else tuple(events[2][1:3])
        )
        sim.move(move)
    if (
        events is not None
        and [list(e) for e in sim.prefix] != events[: len(sim.prefix)]
    ):
        raise ValueError("reference differs")
    fight, lost = results(sim.prefix, 0)
    return {
        "bomb": bomb,
        "senior": senior,
        "fight": fight,
        "lost": lost,
        "events": sim.prefix,
    }


def offers(v, old):
    if not candidate(v, old) or not targets(v, old):
        return []
    proposals = options(v, old)
    if not proposals:
        return []
    out = []
    for m in [old, *proposals]:
        if m[1] in CAMPS:
            continue
        x = encode(agent.actor.search, v, m)
        if x is not None:
            out.append((m, x))
    return out if len(out) > 1 and out[0][0] == old else []


def measure(item):
    n, row = item
    rows = []
    for f, r in enumerate(row["pair"]):
        mem = [Memory(private_setup(r["initial"], p), p, f) for p in range(2)]
        for t, e in enumerate(r["events"][:-1]):
            p, i, j, k, *_ = e
            if not k:
                v = mem[p].decision()
                old = rotate((i, j), p)
                choices = offers(v, old)
                if choices:
                    board = r["initial"]
                    if p:
                        board = [-z for z in board[::-1]]
                    events = reference(r, p, None, None)[0][t:]
                    pairs = []
                    for m, x in choices:
                        y = observe(v, board, m, events if m == old else None)
                        if y is not None:
                            pairs.append({"m": m, "x": x, **y})
                    if len(pairs) > 1:
                        rows.append(
                            {
                                "key": [n + 1, f, p, t],
                                "rank": v.board[old[0]],
                                "options": pairs,
                            }
                        )
            for a in mem:
                a.push(e)
    return {"n": n + 1, "rows": rows}


def run(base, sources, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=agent.setup, initargs=(base,)
    ) as pool:
        for row in pool.map(measure, grouped(sources)):
            append(output, [row])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
