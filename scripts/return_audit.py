"""Check control pairings, forecast accuracy, and tactical regressions before counting."""

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np
import torch
from junqi._engine import defence_lines

from junqi.envs.game import Memory, private_setup, reconstruct
from junqi.search.evidence import Evidence
from junqi.search.paired_reply import check
from junqi.search.rescue import Defence
from junqi.search.safety import choices
from junqi.search.sampling import Sampler, opening
from junqi.search.tree import Simulation
from scripts import return_eval as ev
from scripts.duel_report import assess


def unpack(d):
    return ev.plan.Offer(
        **{
            **d,
            "old": tuple(d["old"]),
            "new": tuple(d["new"]),
            "counts": None if d["counts"] is None else tuple(d["counts"]),
        }
    )


def validate(data, version, records):
    work = {i: (r, possible) for i, r, _, possible in ev.jobs(data, version)}
    results = {}
    for rec in records:
        i, d = rec["game"], rec["branches"]
        if (
            type(i) is not int
            or i not in work
            or i in results
            or not d.keys() <= {"early", "late"}
        ):
            raise ValueError("unexpected or repeated game")
        row, possible = work[i]
        for phase, line in d.items():
            o = unpack(line["offer"])
            late = phase == "late"
            if (
                type(o.ply) is not int
                or o.late is not late
                or type(o.clears) is not bool
                or o.old == o.new
                or (late and o.counts is not None)
            ):
                raise ValueError("invalid offer")
            if o.counts is not None and (
                len(o.counts) != 3
                or any(
                    type(x) is not int or not 0 <= x <= ev.plan.DRAWS for x in o.counts
                )
            ):
                raise ValueError("invalid forecast")
            ev.verify(row, possible[late], line["events"], line["score"], o)
            own = private_setup(row["board"], 0)
            first = row["first"]
            h = row["events"][: o.ply - 1]
            v = reconstruct(own, 0, first, h)
            if (
                o.new not in v.actions
                or v.board[o.new[1]]
                or ev.plan.yields(v, o.old) != o.clears
                or ev.plan.transpose(v, own, 0, first, h) is None
                or not ev.plan.safe_replacement(v, o.old, o.new, Defence(v))
            ):
                raise ValueError("inconsistent alternative")
        results[i] = d
    if work.keys() != results.keys():
        raise ValueError("incomplete screening")
    return results


def verify_live(row, version, d, mode):
    """Rerun either physical seat without reading the selected branch during play."""
    base, head = ev.controller(version)
    phase = "late" if mode == "late" else "early"
    expected = unpack(d[phase]["offer"]) if phase in d else None
    if expected and (mode == "early" or (mode == "forecast" and expected.clears)):
        expected = replace(expected, counts=None)
    selected = ev.select(d, mode)
    target = row if selected == "base" else d[selected]
    for seat in (0, 1):
        trial = ev.plan.Trial(base, mode, head)
        line, score = ev.play(trial, row["board"], row["first"], seat)
        if (trial.offer, line, score) != (expected, target["events"], target["score"]):
            raise ValueError("direct controller disagrees with branching")


def resample(own, first, history, version, expected, repeats):
    """Restore the private plan from the prefix and vary only the matching seed."""
    if repeats < 1 or len(history) != expected.ply - 1:
        raise ValueError("need an exact decision prefix and positive repeat count")
    base, head = ev.controller(version)
    trial = ev.plan.Trial(base, "intent", head)
    state = None
    for t in range(first, len(history), 2):
        move, state = trial.step(own, 0, first, history[:t], state)
        if trial.offer or tuple(history[t][1:3]) != move:
            raise ValueError("earlier decision changed")
    _, post = trial.step(own, 0, first, history, state)
    if trial.offer != expected:
        raise ValueError("cannot reproduce first forecast")
    offers = [expected]
    v = reconstruct(own, 0, first, history)
    for i in range(1, repeats):
        votes = ev.plan.predict(
            base if head is None else base.base,
            trial.fresh(),
            v,
            expected.old,
            expected.new,
            own,
            0,
            first,
            history,
            post,
            seed=ev.plan.SEED + i,
        )
        offers.append(replace(expected, counts=votes))
    return offers


def rank_risk(v, move, square):
    """Look for conditional refutations without inspecting the real enemy army."""
    check(v)
    d = Defence(v)
    if move not in d.guard.hangs or not d.check([move], 3, True):
        raise ValueError("expected a hanging move with a three-reply defence")
    if square not in d.guard.known or len(d.guard.known[square]) < 2:
        raise ValueError("need an uncertain enemy piece")
    pool = sorted(choices(v, guard=d.guard) - d.guard.hangs)
    if not pool:
        raise ValueError("no alternative to examine")
    evidence = Evidence(v.history, stable_sampling=True)
    sampler = Sampler(evidence, [[1] * 12] * len(evidence.options))
    rng = Random(ev.plan.SEED)
    losses = {}
    for rank in sorted(d.guard.known[square]):
        token = evidence.at[square]
        board = opening(v)
        for t, r in sampler.draw(rng, fixed={token: rank}).items():
            board[t] = -r
        sim = Simulation(board, v.history)
        if board[token] != -rank or sim.game.is_terminal() or sim.decision() != v:
            raise ValueError("rank assumption did not reproduce the view")
        # The witness only establishes feasibility. Prove losses for every
        # compatible outcome with that rank, leaving all other masks unchanged.
        masks = d.masks.copy()
        masks[square] = 1 << rank
        result = defence_lines(v.board, masks, v.quiet, pool, 3, False)
        losses[rank] = {a for a, lost in zip(pool, result, strict=True) if lost}
    return set(pool), losses


def classify(v, m):
    counts = assess(v, m)
    if counts["quiet_hanging_piece"]:
        d = Defence(v)
        pool = sorted(choices(v, guard=d.guard) - d.guard.hangs)
        if pool and d.check(pool, 2, True):
            counts["hanging_other_holds_two"] += 1
            if d.check([m], 3, True) and d.check(pool, 3, False) == set(pool):
                counts["hanging_avoids_forced_third_reply"] += 1
    return counts


def reverse_order(h):
    """Count A B undo(B) undo(A), which the ordered screen intentionally omits."""
    return sum(
        h[t][0] == 0
        and all(not e[3] for e in h[t - 6 : t + 1])
        and h[t - 6][1:3] == h[t][1:3][::-1]
        and h[t - 4][1:3] == h[t - 2][1:3][::-1]
        and len(set(tuple(h[t - 6][1:3]) + tuple(h[t - 4][1:3]))) == 4
        for t in range(6, len(h))
    )


def labels(own, first, h):
    mem = Memory(own, 0, first)
    c = Counter(reverse_order=reverse_order(h))
    for e in h:
        if not e[0]:
            c.update(classify(mem.decision(), tuple(e[1:3])))
        mem.push(e)
    return c


def closes(h, ply):
    """Score the predicted event only after both replies have occurred."""
    return len(h) >= ply + 2 and ev.cycles(h[ply - 5 : ply + 2]) == 1


def evaluate(data, results):
    totals = {m: Counter() for m in ("base", *ev.plan.MODES)}
    forecasts = []
    for i, r in enumerate(data, 1):
        branches = results.get(i, {})
        if "early" in branches:
            br = branches["early"]
            o = unpack(br["offer"])
            if o.counts is not None:
                observed = closes(r["events"], o.ply)
                forecasts.append((o.counts[0] / ev.plan.DRAWS, observed))
        own = private_setup(r["board"], 0)
        per_game = {
            label: labels(own, r["first"], row["events"])
            for label, row in {"base": r, **branches}.items()
        }
        totals["base"].update(per_game["base"])
        for m in ev.plan.MODES:
            totals[m].update(per_game[ev.select(branches, m)])
    return totals, forecasts


def describe(totals, forecasts):
    for m, c in totals.items():
        print("audit", m, dict(sorted(c.items())))
    if forecasts:
        q, y = np.asarray(forecasts).T
        print(
            "forecast",
            len(q),
            "observed",
            int(y.sum()),
            "predicted",
            round(q.sum(), 3),
            "hits",
            int(y[q >= 0.5].sum()),
            "positive",
            int((q >= 0.5).sum()),
            "brier",
            round(float(((q - y) ** 2).mean()), 5),
            "always zero",
            round(float(y.mean()), 5),
        )


@torch.no_grad()
def run(source, group, path, verify=(), repeat=(), risk=()):
    ev.search.setup()
    data, version = ev.rows(source, group)
    with path.open() as f:
        results = validate(data, version, map(json.loads, f))
    for i, mode in verify:
        if not 1 <= int(i) <= len(data):
            raise ValueError("unknown game")
        verify_live(data[int(i) - 1], version, results.get(int(i), {}), mode)
        print("verified both seats", i, mode, flush=True)
    for i, count in repeat:
        if "early" not in results.get(i, {}):
            raise ValueError("no early offer")
        r = data[i - 1]
        o = unpack(results[i]["early"]["offer"])
        offers = resample(
            private_setup(r["board"], 0),
            r["first"],
            r["events"][: o.ply - 1],
            version,
            o,
            count,
        )
        print("repeated forecasts", i, [x.counts for x in offers])
        for mode in ("forecast", "intent"):
            print(mode, "accepted", sum(x.accept(mode) for x in offers), "of", count)
    for i, ply, square in risk:
        if not 1 <= i <= len(data):
            raise ValueError("unknown game")
        r = data[i - 1]
        h = r["events"]
        if not 1 <= ply <= len(h) or h[ply - 1][0] != 0:
            raise ValueError("expected own move")
        v = reconstruct(private_setup(r["board"], 0), 0, r["first"], h[: ply - 1])
        pool, losses = rank_risk(v, tuple(h[ply - 1][1:3]), square)
        print(
            "alternatives",
            len(pool),
            "losing by rank",
            {k: len(x) for k, x in losses.items()},
            "union",
            len(set.union(*losses.values())),
        )
    ev.report(data, results)
    describe(*evaluate(data, results))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("group", choices=(*ev.SCHEDULE, "126", "127", "128"))
    p.add_argument("path", type=Path)
    p.add_argument(
        "--verify", nargs=2, metavar=("GAME", "MODE"), action="append", default=[]
    )
    p.add_argument(
        "--repeat",
        nargs=2,
        type=int,
        metavar=("GAME", "COUNT"),
        action="append",
        default=[],
    )
    p.add_argument(
        "--risk",
        nargs=3,
        type=int,
        metavar=("GAME", "PLY", "CELL"),
        action="append",
        default=[],
    )
    run(**vars(p.parse_args()))
