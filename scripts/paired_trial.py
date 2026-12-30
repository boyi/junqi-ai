"""Counterfactual arena with both seats and initiatives, including unchanged games."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from random import Random

import torch

from junqi.agents.inference import neural_prior, probabilities
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.search.access import targets
from junqi.search.camp_plan import keep_cycle
from junqi.search.paired_plan import MODES as ARMS
from junqi.search.paired_plan import PairedSearch
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.afterstate_pairs import load
from scripts.camp_trial import checkpoint as parent
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.matched_cycle import cycle
from scripts.mine_flip import worlds
from scripts.safe_replay import invariant
from scripts.search_arena import identical
from scripts.search_labels import replay_line
from scripts.support_report import summary
from scripts.teach_probe import best

MODES = {
    "reference": ("086", "061"),
    "camp": ("087", "061"),
    "static": ("088S", "061"),
    "one": ("088O", "061"),
    "both": ("088B", "061"),
    "guard": ("088C", "061"),
    "full": ("088", "061"),
    "duel": ("088", "086"),
    "previous": ("088", "087"),
}
VARIANTS = ("086", "087", *ARMS)


def checkpoint(root):
    data = parent(root)
    if not identical(load(root / "087.pt"), data):
        raise ValueError("unexpected parent")
    payload = dict(data, paired088=load(root / "paired.pt"))
    PairedSearch(payload)
    return payload


def setup(root):
    global actors
    torch.set_num_threads(1)
    data = checkpoint(root)
    if not identical(load(root / "088.pt"), data):
        raise ValueError("unexpected 088 weights")
    actors = {k: load_actor(root / (k + ".pt")) for k in ("061", "086", "087", "088")}
    for k in ARMS[:-1]:
        a = load_actor(root / "061.pt")
        a.search = PairedSearch(data, mode=k)
        actors[k] = a


def actions(v, old, review):
    result = {"061": old}
    hold = keep_cycle(v, old)
    for tag in VARIANTS:
        action = review.action(tag)
        result[tag] = action or (hold if tag in ARMS or tag == "087" else old)
    return result


def masked(v, old, review):
    outcomes = actions(v, old, review)
    key = 88132 + len(v.history)
    if cycle(v, old) != keep_cycle(v, old):
        raise ValueError("inconsistent endgame gate")
    if review.parent is None:
        for tag in actors:
            if best(v, invariant(actors[tag], v, Random(key))) != outcomes[tag]:
                raise ValueError("exit depends on hidden army")
        return
    first = actors["088"]
    alts = list(worlds(v, review.parent.proposal.target, key))
    for _, u in alts:
        if (
            u != v
            or first.search.review(first, u, old, neural_prior(first, u)) != review
        ):
            raise ValueError("forecast changed under hidden replacement")
    for tag, a in actors.items():
        probs = probabilities(a, v)
        if best(v, probs) != outcomes[tag] or any(
            probabilities(a, u) != probs for _, u in alts
        ):
            raise ValueError("hidden-dependent policy")


def proposals(r, verify):
    first = {}
    log = []
    a = actors["088"]
    memories = [Memory(private_setup(r["initial"], p), p, r["first"]) for p in (0, 1)]
    for t, e in enumerate(r["events"]):
        p = e[0]
        if not e[3] and (t <= 90 or 48 <= memories[p].quiet < 69):
            v = memories[p].decision()
            old = rotate(e[1:3], p)
            late = keep_cycle(v, old) != old
            if late or targets(v, old):
                review = a.search.review(a, v, old, neural_prior(a, v))
                if review.parent or late:
                    if verify:
                        masked(v, old, review)
                    j = review.parent.proposal.target if review.parent else None
                    moves = actions(v, old, review)
                    for k, m in moves.items():
                        if m != old:
                            first.setdefault((k, p), (t, p, m, j))
                    log.append(dict(t=t, p=p, old=old, moves=moves, **asdict(review)))
        for memory in memories:
            memory.push(e)
    return log, first


def finish(board, v, m, a, b, cache):
    sim = Simulation(board, v.history)
    if sim.decision() != v:
        raise ValueError("incompatible opening")
    sim.move(m)
    while not sim.game.is_terminal():
        u = sim.decision()
        if u not in cache:
            old = best(u, probabilities(actors["061"], u))
            agent = actors["088"]
            review = agent.search.review(agent, u, old, neural_prior(agent, u))
            cache[u] = actions(u, old, review)
        sim.move(cache[u][b if sim.game.current_player() else a])
    return {"events": sim.prefix, "score": (1 + sim.game.get_rewards()[0]) / 2}


def fork(first, mode, p):
    a, b = MODES[mode]
    return min((first[k] for k in ((a, p), (b, 1 - p)) if k in first), default=None)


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
        with (args.root / "088.pt").open("xb") as f:
            torch.save(checkpoint(args.root), f)
    elif args.source and args.output:
        run(args.root, args.source, args.output, args.workers, args.verify)
    else:
        p.error("specify --build or a source and output")
