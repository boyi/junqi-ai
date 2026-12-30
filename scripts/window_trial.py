"""Run complete initiative and seat swaps, sharing only identical private prefixes."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from junqi._engine import moves

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.search.access import targets
from junqi.search.camp_plan import keep_cycle
from junqi.search.evidence import Evidence
from junqi.search.guard import after
from junqi.search.paired_reply import check
from junqi.search.sampling import supported
from junqi.search.tree import Simulation
from junqi.training.branches import decision
from junqi.training.storage import append, records
from scripts.afterstate_pairs import load
from scripts.check_draws import choose
from scripts.deadline_pairs import inputs
from scripts.habit_audit import score
from scripts.paired_trial import actions
from scripts.search_labels import replay_line
from scripts.window_policy import WindowSearch, reasons

MATCHES = {
    "primary": ("089", "088"),
    "reference": ("089", "086"),
    "full": ("089", "061"),
    "parent": ("088", "061"),
    "flag": ("flag", "061"),
    "defend": ("defend", "061"),
    "camp": ("camp", "061"),
    "geometry": ("geometry", "061"),
}
TAGS = tuple(sorted({k for pair in MATCHES.values() for k in pair}))


def setup(root):
    global actors
    torch.set_num_threads(1)
    actors = {k: load_actor(root / (k + ".pt")) for k in ("061", "086", "088")}
    actors["089"] = load_actor(root / "088.pt")
    actors["089"].search = WindowSearch(load(root / "088.pt"))


def exposed_hq(v, old, m):
    known = supported(Evidence(v.history))

    def attacked(h):
        b = after(list(v.board), *h)
        return {j for i, j in moves(b, 0) if i == h[1] and 12 in known.get(j, ())}

    return bool(attacked(old) - attacked(m))


def decide(v, old):
    check(v)
    out = {k: old for k in TAGS}
    cycle = keep_cycle(v, old)
    if not targets(v, old) and old == cycle:
        return out, (), None
    a = actors["088"]
    d = a.search.review(a, v, old, neural_prior(a, v))
    if not d.parent and old == cycle:
        return out, (), None
    legacy = actions(v, old, d)
    why = reasons(v, old, d)
    out["086"] = legacy["086"]
    out["088"] = legacy["088"]
    out["089"] = cycle if why else out["088"]
    for tag in ("flag", "defend", "camp"):
        out[tag] = cycle if tag in why else out["088"]
    simple = d.pairs and d.action() and exposed_hq(v, old, d.action())
    out["geometry"] = cycle if simple else out["088"]
    return out, why, d


def control(r):
    first = {}
    offers = []
    memories = [Memory(private_setup(r["initial"], p), p, r["first"]) for p in (0, 1)]
    for t, e in enumerate(r["events"]):
        p = e[0]
        if not e[3] and (t <= 90 or 48 <= memories[p].quiet < 69):
            v = memories[p].decision()
            old = rotate(e[1:3], p)
            choices, why, d = decide(v, old)
            if d is not None:
                for tag, h in choices.items():
                    if h != old:
                        first.setdefault((tag, p), (t, p, h))
                offers.append(
                    {
                        "t": t,
                        "p": p,
                        "moves": choices,
                        "why": why,
                        "paired": bool(d.pairs),
                    }
                )
        for mem in memories:
            mem.push(e)
    return offers, first


def play(b, v, m, us, them, cache):
    sim = Simulation(b, v.history)
    if sim.decision() != v:
        raise ValueError("divergent private view")
    sim.move(m)
    while not sim.game.is_terminal():
        u = sim.decision()
        if u not in cache:
            cache[u] = decide(u, choose(actors["061"], u))[:2]
        sim.move(cache[u][0][them if sim.game.current_player() else us])
    return {"score": (1 + sim.game.get_rewards()[0]) / 2, "events": sim.prefix}


def group(job):
    row, saved = job
    logs = []
    games = []
    cache = {}
    for f, r in enumerate(row["pair"]):
        offers, first = control(r)
        logs.append(offers)
        for key, roles in MATCHES.items():
            for seat in (0, 1):
                found = min(
                    (
                        first[k]
                        for k in ((roles[0], seat), (roles[1], 1 - seat))
                        if k in first
                    ),
                    default=None,
                )
                if not found:
                    continue
                t, p, m = found
                b = r["initial"] if not p else [-x for x in r["initial"][::-1]]
                v = decision(r, t)
                us, them = roles if p == seat else roles[::-1]
                seq = (
                    saved["games"][len(games)]["line"]
                    if saved
                    else play(b, v, m, us, them, cache)
                )
                replay_line(b, v, m, seq)
                points = seq["score"] if p == seat else 1 - seq["score"]
                games.append(
                    {
                        "first": f,
                        "side": seat,
                        "mover": p,
                        "t": t,
                        "mode": key,
                        "move": m,
                        "base": score(r, seat),
                        "score": points,
                        "line": seq,
                    }
                )
    result = {"key": row["key"], "plans": logs, "games": games}
    if saved is not None and json.loads(json.dumps(result)) != saved:
        raise ValueError("changed decision or score")
    return result


def run(root, source, target, workers, verify):
    if verify:
        jobs = zip(inputs(source), records(target), strict=True)
    else:
        target.touch(exist_ok=False)
        jobs = ((r, None) for r in inputs(source))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(root,)) as pool:
        for i, row in enumerate(pool.map(group, jobs), 1):
            if not verify:
                append(target, [row])
            print(i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.root, a.source, a.target, a.workers, a.verify)
