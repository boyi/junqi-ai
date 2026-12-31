"""Pressure-test a 111C pledge against every first reply in sampled armies."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models.policy import load_actor
from junqi.search import flank, last_guard
from junqi.search.evidence import Evidence
from junqi.search.recall import survey
from junqi.search.rescue import Defence
from junqi.search.sampling import token_support
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.check_draws import choose
from scripts.flank_trial import seats
from scripts.intruder_pressure import check_terminal, second_replies


def inspect_reply(actor, v, plan):
    d = Defence(v)
    safe = d.check(v.actions, 1, True)
    # Only one ply of our policy remains here. When every action is safe,
    # any representative also covers a renewal of the expiring plan.
    if plan.remaining == 1 and len(safe) == len(v.actions):
        return v.actions[0], False, True
    m = flank.resume(actor, v, choose(actor, v), plan).move
    risk = m not in safe
    if (
        plan.remaining == 2
        and risk
        and set(v.actions) - d.check(v.actions, 2, False) != {m}
    ):
        raise ValueError("earlier risk without a unique escape")
    e = Evidence(v.history)
    e.options[plan.token] &= set(plan.ranks)
    try:
        support = token_support(e)
    except ValueError:
        return m, risk, False
    # Recheck the whole remaining horizon, including all legal last replies,
    # on the public rank masks. No knowledge of the sampled army is used.
    for cell, token in e.at.items():
        d.masks[cell] = sum(1 << r for r in support[token])
    if not d.check([m], plan.remaining, True):
        raise ValueError("unverified continuation")
    return m, risk, True


def exercise(actor, v, plan, totals):
    cell = v.history[-1][2]
    ranks = Defence(v).guard.known[cell]
    samples = survey(v, cell, ranks)
    if len(samples) != 3 * len(ranks):
        raise ValueError("incomplete rank sample")
    totals["roots"] += 1
    seen = {}
    for b, sim in samples:
        if sim.decision() != v:
            raise ValueError("incorrect private view")
        protected = -b[plan.token] in plan.ranks
        totals["draws"] += 1
        totals["protected"] += protected
        sim.move(plan.move)
        if check_terminal(sim.game):
            continue
        for reply in sim.decision().actions:
            totals["first"] += 1
            s = Simulation(b, v.history)
            s.move(plan.move)
            s.move(reply)
            if check_terminal(s.game):
                continue
            u = s.decision()
            if u not in seen:
                seen[u] = inspect_reply(actor, u, plan)
            m, risk, verified = seen[u]
            if protected and not verified:
                raise ValueError("lost protected hypothesis")
            if plan.remaining == 2 and risk:
                totals["exception"] += 1
            if not protected and (plan.remaining == 1 or risk):
                totals["outside"] += 1
                continue
            s.move(m)
            totals["second"] += second_replies(s, b)
            if plan.remaining == 2 and protected:
                totals["held_three"] += 1
    totals["views"] += len(seen)


def run(base, control, trial, paths):
    torch.set_num_threads(1)
    actor = load_actor(base)
    totals = Counter()
    for (n, row), parent, record in zip(
        grouped(paths), records(control), records(trial), strict=True
    ):
        if any(x["n"] != n or x["key"] != row["key"] for x in (parent, record)):
            raise ValueError("wrong trial order")
        if not record["games"]:
            continue
        data = {(f, p): (b, ev) for f, p, b, ev, _, _ in seats(row, parent)}
        for g in record["games"]:
            f, p = g["first"], g["side"]
            b, ev = data[f, p]
            events = ev[: g["trace"][0]["t"]] + g["line"]["events"]
            for step in g["trace"]:
                if step["follow"]:
                    continue
                v = reconstruct(private_setup(b, 0), 0, f ^ p, events[: step["t"]])
                old = choose(actor, v)
                policy = flank if step.get("renewed") else last_guard
                q = policy.rescue(actor, v, old)
                plan = q.pending
                if (
                    list(old) != step["old"]
                    or not plan
                    or list(plan.move) != step["move"]
                    or list(plan.ranks) != step["ranks"]
                    or plan.token != step["token"]
                    or plan.remaining + 1 != step["depth"]
                ):
                    raise ValueError("unreproducible pledge")
                exercise(actor, v, plan, totals)
                print(n + 1, totals, flush=True)
    print("complete", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    run(**vars(p.parse_args()))
