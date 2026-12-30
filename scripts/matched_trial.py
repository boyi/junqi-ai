"""Run matched-return variants from their first departures on both sides of a board."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.models.policy import load_actor
from junqi.search.access import offers
from junqi.search.matched_plan import MatchedSearch
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.access_rows import planned
from scripts.afterstate_pairs import load
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.intent_trial import checkpoint as parent
from scripts.mine_flip import worlds
from scripts.search_arena import identical
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.teach_probe import best

MODES = {
    "reference": ("084", "061"),
    "intent": ("085", "061"),
    "base": ("086B", "061"),
    "raw": ("086R", "061"),
    "direct": ("086M", "061"),
    "matched": ("086", "061"),
    "duel": ("086", "084"),
    "prev": ("086", "085"),
}
VARIANTS = ("084", "085", "086B", "086R", "086M", "086")


def checkpoint(root):
    data = parent(root)
    if not identical(load(root / "085.pt"), data):
        raise ValueError("unexpected 085 weights")
    out = dict(data, matched086=load(root / "matched.pt"))
    MatchedSearch(out)
    return out


def setup(root):
    global actors
    torch.set_num_threads(1)
    data = checkpoint(root)
    if not identical(data, load(root / "086.pt")):
        raise ValueError("unexpected 086 weights")
    actors = {
        tag: load_actor(root / (tag + ".pt")) for tag in ("061", "084", "085", "086")
    }
    for tag in ("086B", "086R", "086M"):
        a = load_actor(root / "061.pt")
        a.search = MatchedSearch(data, mode=tag)
        actors[tag] = a


def masked(v, old, plan):
    j = plan.proposal.target
    alternatives = list(worlds(v, j, 86062 + len(v.history)))
    matched = actors["086"]
    for _, u in alternatives:
        if (
            u != v
            or matched.search.plan(matched, u, old, neural_prior(matched, u)) != plan
        ):
            raise ValueError("visible estimates changed under a rank replacement")
    for tag, actor in actors.items():
        action = old if tag == "061" else (plan.action(tag) or old)
        dist = probabilities(actor, v)
        if best(v, dist) != action:
            raise ValueError("unexpected actor decision")
        for _, u in alternatives:
            if u != v or probabilities(actor, u) != dist:
                raise ValueError("policy changed in compatible army")


def proposals(r, verify):
    first = {}
    log = []
    a = actors["086"]
    for t, p, v, old, prepared in planned(r):
        if not prepared[-1] or all((k, p) in first for k in VARIANTS):
            continue
        plan = a.search.plan(a, v, old, neural_prior(a, v), prepared)
        if not plan:
            continue
        if verify:
            masked(v, old, plan)
        for tag in VARIANTS:
            m = plan.action(tag)
            if m:
                first.setdefault((tag, p), (t, p, m, plan.proposal.target))
        log.append(dict(t=t, p=p, old=old, **asdict(plan)))
    return log, first


def fork(first, mode, p):
    a, b = MODES[mode]
    return min((first[k] for k in ((a, p), (b, 1 - p)) if k in first), default=None)


def finish(board, v, m, a, b, cache):
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("incompatible opening")
    sim.move(m)
    while not sim.game.is_terminal():
        u = sim.decision()
        # Only the masked observation is shared across repeated suffixes. Each
        # variant keeps making its own decisions, even after an identical move.
        if u not in cache:
            ref = actors["061"]
            old = best(u, probabilities(ref, u))
            moves = {"061": old}
            actor = actors["086"]
            prepared = offers(u, old)
            plan = (
                actor.search.plan(actor, u, old, neural_prior(actor, u), prepared)
                if prepared and prepared[-1]
                else None
            )
            for tag in VARIANTS:
                moves[tag] = (plan.action(tag) if plan else None) or old
            cache[u] = moves
        sim.move(cache[u][b if sim.game.current_player() else a])
    return {"events": sim.prefix, "score": (1 + sim.game.get_rewards()[0]) / 2}


def group(task):
    row, saved = task
    logs = []
    games = []
    cache = {}
    for f, r in enumerate(row["pair"]):
        log, first = proposals(r, saved is not None)
        logs.append(log)
        for mode, roles in MODES.items():
            for p in (0, 1):
                change = fork(first, mode, p)
                if not change:
                    continue
                t, mover, m, j = change
                board = (
                    r["initial"] if not mover else [-x for x in reversed(r["initial"])]
                )
                v = decision(r, t)
                a, b = roles if mover == p else roles[::-1]
                line = (
                    finish(board, v, m, a, b, cache)
                    if saved is None
                    else saved["games"][len(games)]["line"]
                )
                replay_line(board, v, m, line)
                points = line["score"] if mover == p else 1 - line["score"]
                games.append(
                    {
                        "mode": mode,
                        "first": f,
                        "side": p,
                        "mover": mover,
                        "t": t,
                        "move": m,
                        "target": j,
                        "base": score(r, p),
                        "score": points,
                        "line": line,
                    }
                )
    out = {"key": row["key"], "plans": logs, "games": games}
    if saved is not None and json.loads(json.dumps(out)) != saved:
        raise ValueError("mismatch in recorded divergence, forecast or outcome")
    return out


def totals(row, z):
    if row["key"] != z["key"]:
        raise ValueError("layout mismatch")
    ref = [score(r, p) for p in (0, 1) for r in row["pair"]]
    result = {k: ref.copy() for k in MODES}
    seen = set()
    for x in z["games"]:
        p, f, k = x["side"], x["first"], x["mode"]
        if (
            (k, p, f) in seen
            or p not in (0, 1)
            or f not in (0, 1)
            or x["mover"] not in (0, 1)
        ):
            raise ValueError("duplicate game or invalid seat")
        seen.add((k, p, f))
        if k not in MODES or (MODES[k][1] == "061" and p != x["mover"]):
            raise ValueError("inconsistent first departure")
        value = x["line"]["score"]
        expected = value if p == x["mover"] else 1 - value
        if x["score"] != expected or x["base"] != ref[2 * p + f]:
            raise ValueError("incorrect perspective")
        result[k][2 * p + f] = expected
    return result


def run(root, source, output, workers, verify):
    if verify:
        jobs = zip(inputs(source), records(output), strict=True)
    else:
        output.touch(exist_ok=False)
        jobs = ((row, None) for row in inputs(source))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for z in pool.map(group, jobs):
            if not verify:
                append(output, [z])
    boards = [
        totals(r, z) for r, z in zip(inputs(source), records(output), strict=True)
    ]
    for k in MODES:
        print(k, summary([x[k] for x in boards]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.build:
        with (args.root / "086.pt").open("xb") as f:
            torch.save(checkpoint(args.root), f)
    elif args.source and args.output:
        run(args.root, args.source, args.output, args.workers, args.verify)
    else:
        p.error("specify --build or a source and output")
