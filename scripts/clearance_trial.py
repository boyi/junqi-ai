"""Play 084 against 061 and 082Q from the earliest departure by either player."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.models.policy import load_actor
from junqi.search.clearance_plan import ClearanceSearch
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.access_rows import planned
from scripts.afterstate_pairs import load
from scripts.deadline_pairs import inputs
from scripts.engineer_pairs import finish
from scripts.habit_audit import score
from scripts.mine_flip import worlds
from scripts.route_trial import players
from scripts.search_arena import identical
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.timing_trial import checkpoint as parent

MODES = {
    "route": ("082Q", "061"),
    "open": ("084U", "061"),
    "value": ("084", "061"),
    "duel": ("084", "082Q"),
}


def checkpoint(root):
    data = dict(parent(root), clearance084=load(root / "clearance.pt"))
    ClearanceSearch(data)
    return data


def setup(root):
    global actors
    torch.set_num_threads(1)
    base, route = players(root)
    data = checkpoint(root)
    if not identical(load(root / "084.pt"), data):
        raise ValueError("mismatched 084 weights")
    free = load_actor(root / "061.pt")
    free.search = ClearanceSearch(data, unscored=True)
    actors = {
        "061": base,
        "082Q": route,
        "084U": free,
        "084": load_actor(root / "084.pt"),
    }


def masked(tag, v, m, j, t):
    actor = actors[tag]
    dist = probabilities(actor, v)
    if v.actions[dist.index(max(dist))] != m:
        raise ValueError("unexpected reference move")
    for _, u in worlds(v, j, 84000 + t):
        if v != u or probabilities(actor, u) != dist:
            raise ValueError("decision changed across compatible armies")


def offers(r, check):
    decisions = []
    first = {}
    for t, p, v, old, prepared in planned(r):
        if not prepared[-1] or all(
            (tag, p) in first for tag in ("082Q", "084", "084U")
        ):
            continue
        prior = neural_prior(actors["061"], v)
        plan = actors["084"].search.evaluate(v, old, prior, prepared)
        if not plan:
            continue
        q = actors["082Q"].search.proposal(v, old, prior, prepared)
        moves = {
            "082Q": q[1] if q else None,
            "084": plan.selected,
            "084U": plan.protected,
        }
        if check:
            masked("061", v, old, plan.target, t)
            for name, m in moves.items():
                masked(name, v, m or old, plan.target, t)
        for tag, m in moves.items():
            if m is not None:
                first.setdefault((tag, p), (t, p, m, plan.target))
        decisions.append(
            {"t": t, "p": p, "old": old, "route": moves["082Q"], **asdict(plan)}
        )
    return decisions, first


def earliest(first, mode, p):
    focus, rival = MODES[mode]
    candidates = [first[k] for k in [(focus, p), (rival, 1 - p)] if k in first]
    return min(candidates) if candidates else None


def group(task):
    row, saved = task
    check = saved is not None
    logs = []
    games = []
    for f, r in enumerate(row["pair"]):
        plans, first = offers(r, check)
        logs.append(plans)
        for mode, (focus, rival) in MODES.items():
            for p in (0, 1):
                fork = earliest(first, mode, p)
                if not fork:
                    continue
                t, side, m, target = fork
                v = decision(r, t)
                a, b = (focus, rival) if side == p else (rival, focus)
                board = (
                    r["initial"] if side == 0 else [-k for k in reversed(r["initial"])]
                )
                line = (
                    saved["games"][len(games)]["line"]
                    if check
                    else finish(board, v, m, actors[a], actors[b])
                )
                replay_line(board, v, m, line)
                points = line["score"] if p == side else 1 - line["score"]
                games.append(
                    {
                        "mode": mode,
                        "first": f,
                        "side": p,
                        "mover": side,
                        "t": t,
                        "move": m,
                        "target": target,
                        "base": score(r, p),
                        "score": points,
                        "line": line,
                    }
                )
    out = {"key": row["key"], "plans": logs, "games": games}
    if check and json.loads(json.dumps(out)) != saved:
        raise ValueError("archive decision, score or seat changed")
    return out


def totals(row, archive):
    if row["key"] != archive["key"]:
        raise ValueError("layout order changed")
    base = [score(r, p) for p in (0, 1) for r in row["pair"]]
    points = {k: base.copy() for k in MODES}
    seen = set()
    for x in archive["games"]:
        p, f = x["side"], x["first"]
        k = (x["mode"], p, f)
        if k in seen or p not in (0, 1) or f not in (0, 1):
            raise ValueError("duplicate or invalid seat")
        seen.add(k)
        s = x["line"]["score"]
        expected = s if p == x["mover"] else 1 - s
        if x["base"] != base[2 * p + f] or x["score"] != expected:
            raise ValueError("incorrect score orientation")
        points[x["mode"]][2 * p + f] = expected
    return points


def run(root, source, output, workers, verify):
    if verify:
        tasks = zip(inputs(source), records(output), strict=True)
    else:
        output.touch(exist_ok=False)
        tasks = ((row, None) for row in inputs(source))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for i, item in enumerate(pool.map(group, tasks), 1):
            if not verify:
                append(output, [item])
            if i % 16 == 0:
                print(i, flush=True)
    results = [
        totals(x, y) for x, y in zip(inputs(source), records(output), strict=True)
    ]
    for mode in MODES:
        print(mode, summary([r[mode] for r in results]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if args.build:
        with (args.root / "084.pt").open("xb") as f:
            torch.save(checkpoint(args.root), f)
    elif args.source is not None and args.output is not None:
        run(args.root, args.source, args.output, args.workers, args.verify)
    else:
        p.error("expected a source and an output")
