"""Compare learned and fixed ordering on identical 112C controls versus 061."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.models import finisher
from junqi.models.policy import load_actor
from junqi.search import finish
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.quiet_trial import controls
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line


def seats(row, t, c, b, q):
    prev = {(g["first"], g["side"]): g for g in q["games"]}
    if len(prev) != len(q["games"]):
        raise ValueError("duplicate control branch")
    for f, p, board, ev, score in controls(row, t, c, b):
        if score != q["before"][2 * p + f]:
            raise ValueError("wrong 112B score")
        g = prev.pop((f, p), None)
        if g:
            at = g["trace"][0]["t"]
            if ev[at][:3] != [0, *g["trace"][0]["old"]]:
                raise ValueError("wrong 112C fork")
            ev = ev[:at] + g["line"]["events"]
            score = g["line"]["score"]
        yield f, p, board, ev, score
    if prev:
        raise ValueError("unknown control seat")


def setup(base, model):
    global actor, net
    torch.set_num_threads(1)
    actor = load_actor(base)
    net = finisher.load(model)


def play(board, v, plan, *, opponent=None):
    s = Simulation(board, v.history)
    if s.decision() != v:
        raise ValueError("incorrect private prefix")
    first = plan.move
    s.move(first)
    while not s.game.is_terminal():
        u = s.decision()
        if s.game.current_player():
            s.move(choose(actor if opponent is None else opponent, u))
        else:
            nxt = finish.resume(u, plan)
            verify(u, plan, nxt, policy=finish.resume)
            plan = nxt
            s.move(plan.move)
    if s.game.get_rewards()[0] != 1:
        raise ArithmeticError("failed attack")
    line = {"score": 1.0, "events": s.prefix}
    replay_line(board, v, first, line)
    return line


def run_seats(job):
    (n, row), t, c, b, q = job
    if any(n != r["n"] or row["key"] != r["key"] for r in (t, c, b, q)):
        raise ValueError("wrong control layout")
    before = q["before"][:]
    games = []
    counts = [0, 0]
    for f, p, board, events, score in seats(row, t, c, b, q):
        before[2 * p + f] = score
        found = set()
        mem = Memory(private_setup(board, 0), 0, f ^ p)
        for k, e in enumerate(events):
            if not e[0] and finish.eligible(mem.board):
                v = mem.decision()
                if finish.opportunity(v):
                    old = tuple(e[1:3])
                    for mode, model in enumerate((None, net)):
                        if mode in found:
                            continue
                        counts[mode] += 1
                        plan = finish.start(model, v, old)
                        if plan is None:
                            continue
                        found.add(mode)
                        verify(
                            v,
                            old,
                            plan,
                            policy=lambda u, a, m=model: finish.start(m, u, a),
                        )
                        line = play(board, v, plan)
                        changed = next(
                            (
                                j
                                for j, x in enumerate(line["events"])
                                if k + j >= len(events) or tuple(events[k + j]) != x
                            ),
                            None,
                        )
                        if changed is None:
                            if k + len(line["events"]) != len(events) or score != 1:
                                raise ValueError("wrong control terminal")
                        elif changed % 2:
                            raise ValueError("opponent changed without intervention")
                        games.append(
                            {
                                "first": f,
                                "side": p,
                                "mode": mode,
                                "t": k,
                                "old": old,
                                "move": plan.move,
                                "changed": changed,
                                "line": line,
                            }
                        )
                    if len(found) == 2:
                        break
            mem.push(e)
    return {
        "n": n,
        "key": row["key"],
        "before": before,
        "counts": counts,
        "games": games,
    }


def scores(z, mode):
    pts = z["before"][:]
    for g in z["games"]:
        if g["mode"] == mode:
            pts[g["side"] * 2 + g["first"]] = g["line"]["score"]
    return pts


def run(
    base, model, tempo, parent, balanced, quiet, out, paths, workers=3, check=False
):
    expected = records(out) if check else None
    if not check:
        out.touch(exist_ok=False)
    jobs = zip(
        grouped(paths),
        records(tempo),
        records(parent),
        records(balanced),
        records(quiet),
        strict=True,
    )
    before = []
    after = [[], []]
    proofs = [0, 0]
    changed = [0, 0]
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, model)
    ) as pool:
        for z in pool.map(run_seats, jobs, chunksize=4):
            if check:
                if next(expected, None) != json.loads(json.dumps(z)):
                    raise ValueError("changed evaluation")
            else:
                append(out, [z])
            before.append(z["before"])
            for mode in (0, 1):
                after[mode].append(scores(z, mode))
            for g in z["games"]:
                proofs[g["mode"]] += 1
                changed[g["mode"]] += int(g["changed"] is not None)
            if len(before) % 64 == 0:
                print(len(before), proofs, changed, flush=True)
    if not before or check and next(expected, None) is not None:
        raise ValueError("incorrect length")
    print("proofs", proofs, "changed", changed)
    for pts, name in zip(after, ("fixed", "113"), strict=True):
        report(before, pts, labels=("112C", name))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "model", "tempo", "parent", "balanced", "quiet", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--check", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
