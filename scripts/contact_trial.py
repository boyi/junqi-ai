"""Play 097 or 098 against 061, sharing only identical prefixes of verified 096 games."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, rotate
from junqi.models import survivor
from junqi.models.contact_risk import eligible, restore
from junqi.search import contact_reply, counter, sequence, shield_contact
from junqi.search.tree import Simulation
from junqi.training.storage import append, records
from scripts import siege_trial as trial
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.habit_audit import score
from scripts.recall_trial import report, verify
from scripts.search_labels import replay_line

SEQUENCE_MODES = ("sequence", "prior", "unfiltered", "exposed")


def setup(base, weights, mode):
    global nets, loose, guarded, policy
    trial.setup(base)
    policy = mode
    if mode in SEQUENCE_MODES:
        nets = (
            ()
            if mode == "prior"
            else survivor.restore(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        )
        return
    nets = (
        restore(
            torch.load(weights, map_location="cpu", weights_only=True),
            "track" if mode in ("loose", "guarded") else mode,
        )
        if mode != "061"
        else ()
    )
    loose = mode == "loose"
    guarded = mode == "guarded"


def decide(v, state):
    if policy in SEQUENCE_MODES:
        return sequence.decide(
            trial.actor,
            nets,
            v,
            state,
            unfiltered=policy == "unfiltered",
            exposed=policy == "exposed",
        )
    if guarded:
        return contact_reply.decide(trial.actor, nets, v, state)
    return shield_contact.decide(trial.actor, nets, v, state, loose=loose)


def index(row, ref):
    entries = {(g["first"], g["side"]): g for g in ref["games"]}
    if (
        row["key"] != ref["key"]
        or len(entries) != len(ref["games"])
        or any(f not in (0, 1) or p not in (0, 1) for f, p in entries)
    ):
        raise ValueError("invalid reference")
    return entries


def reference(r, p, parent, main):
    events = [
        [
            side ^ p,
            *rotate((i, j), p),
            o,
            *([59 - z if z >= 0 else -1 for z in (c, h)] if p else [h, c]),
        ]
        for side, i, j, o, h, c in r["events"]
    ]
    points = score(r, p)
    trace = {}
    for g in (parent, main):
        if not g:
            continue
        t = g["trace"][0]["t"]
        if (
            points != g["base"]
            or events[t][0] != 0
            or events[t][1:3] != g["trace"][0]["old"]
        ):
            raise ValueError("wrong departure")
        trace = {k: z for k, z in trace.items() if k < t}
        events = events[:t] + g["line"]["events"]
        points = g["line"]["score"]
        for z in g["trace"]:
            if events[z["t"]][:3] != [0, *z["move"]]:
                raise ValueError("bad reference trace")
            trace[z["t"]] = z
    return events, points, trace


def proposals(own, first, events, trace):
    mem = Memory(own, 0, first)
    for t, e in enumerate(events):
        p, i, j = e[:3]
        if policy in SEQUENCE_MODES:
            if (
                not p
                and survivor.candidate(mem, (i, j))
                and t not in trace
                and not any(trace.get(t - 2, {}).get("state", ()))
            ):
                v = mem.decision()
                pick = sequence.change(
                    trial.actor,
                    nets,
                    v,
                    (i, j),
                    unfiltered=policy == "unfiltered",
                    exposed=policy == "exposed",
                )
                if pick:
                    yield v, (i, j), counter.EMPTY, pick
        elif not p and 5 <= mem.board[i] <= 9 and mem.board[j] == -13 and mem.moved[j]:
            remaining, replies = trace.get(t - 2, {}).get("state", (0, ()))
            mode = trace.get(t, {}).get("mode", "base")
            if mode in ("base", "siege") and not replies:
                v = mem.decision()
                state = counter.State(remaining)
                if not eligible(v, (i, j)):
                    raise ValueError("inconsistent contact")
                pick = shield_contact.change(
                    trial.actor, nets, v, (i, j), state, loose=loose
                )
                if guarded and pick:
                    ref, _, pick = decide(v, state)
                    if ref.move != (i, j):
                        raise ValueError("wrong parent at proposed exchange")
                if pick:
                    yield v, (i, j), state, pick
        mem.push(e)


def finish(board, v, move, state, pick):
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("incorrect prefix")
    trace = []
    while True:
        result = decide(v, state)
        ref, q, selected = result
        if not trace and (ref.move != move or selected != pick):
            raise ValueError("cannot reproduce proposal")
        if q.kind != "base":
            verify(v, state, result, policy=decide)
            trace.append(
                {
                    "t": len(v.history),
                    "mode": q.kind,
                    "old": ref.move,
                    "move": q.move,
                    "state": q.state,
                    **(
                        {"exchange": selected._asdict() if selected else None}
                        if policy in SEQUENCE_MODES
                        else {"risk": selected.risk if selected else None}
                    ),
                }
            )
        state = q.state
        sim.move(q.move)
        if sim.game.is_terminal():
            break
        sim.move(choose(trial.actor, sim.decision()))
        if sim.game.is_terminal():
            break
        v = sim.decision()
    return trace, {"score": (1 + sim.game.get_rewards()[0]) / 2, "events": sim.prefix}


def contest(item):
    (_, row), prev, main = item
    a = index(row, prev)
    b = index(row, main)
    if any(g["mode"] != "095" for g in a.values()):
        raise ValueError("wrong parent")
    games = []
    before = []
    after = []
    for p in (0, 1):
        for f, r in enumerate(row["pair"]):
            events, points, trace = reference(r, p, a.get((f, p)), b.get((f, p)))
            before.append(points)
            board = [-x for x in r["initial"][::-1]] if p else r["initial"]
            own = private_setup(board, 0)
            for v, m, state, pick in proposals(own, f ^ p, events, trace):
                log, line = finish(board, v, m, state, pick)
                replay_line(board, v, pick.move, line)
                games.append(
                    {"first": f, "side": p, "base": points, "trace": log, "line": line}
                )
                points = line["score"]
                break
            after.append(points)
    return {"key": row["key"], "games": games}, before, after


def run(base, weights, sources, parent, main, output, workers, mode, check):
    if not check:
        output.touch(exist_ok=False)
    expected = records(output) if check else None
    items = zip(grouped(sources), records(parent), records(main), strict=True)
    before, after = [], []
    total = 0
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, weights, mode)
    ) as pool:
        for out, a, b in pool.map(contest, items):
            out["policy"] = mode
            if check:
                if json.loads(json.dumps(out)) != next(expected, None):
                    raise ValueError("replay mismatch")
            else:
                append(output, [out])
            before.append(a)
            after.append(b)
            total += len(out["games"])
    if check and next(expected, None) is not None:
        raise ValueError("extra result")
    print(mode, "changed games", total)
    report(before, after, labels=("096", "098" if mode in SEQUENCE_MODES else "097"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("parent", type=Path)
    p.add_argument("main", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--mode",
        choices=["061", "static", "track", "loose", "guarded", *SEQUENCE_MODES],
        default="track",
    )
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
