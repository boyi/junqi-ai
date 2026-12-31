"""Verify submitted decisions and test their fixed continuations on fresh draws."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import escape_plan as plan
from scripts import escape_eval as trial

report = trial.report


def observation(own, first, h, t):
    v = reconstruct(own, 0, first, h[:t])
    if v != reconstruct(own[::-1], 1, 1 - first, list(map(reverse, h[:t]))):
        raise ValueError("seat changed public history")
    return v


def outcome(b, first, h):
    game = Game(b, first)
    for e in h:
        if game.step(tuple(e[1:3])) != e:
            raise ValueError("bad event")
    if not game.is_terminal():
        raise ValueError("unfinished game")
    side, reason = game.result()
    score = (game.get_rewards()[0] + 1) / 2
    if side != 1:
        return score, "win" if side == 0 else "draw", None
    delay = None
    if len(h) >= 2:
        v = observation(private_setup(b, 0), first, h, len(h) - 2)
        m = tuple(h[-2][1:3])
        if plan.last(v, m):
            d = plan.Defence(v)
            held = d.check(v.actions, 1, True)
            if m in held:
                raise ValueError("referee contradicted one-turn safety")
            if held:
                if d.check(sorted(held), 2, True):
                    delay = "two_safe"
                elif d.check(sorted(held), 2, False) == held:
                    delay = "only_delay"
                else:
                    delay = "one_safe"
    return score, reason, delay


def covers(p, q):
    """Sufficient, not necessary. Test every allowed witness, with no refit."""
    return bool(q.covered) and all(
        event in p.replies and set(p.replies[event]) <= set(safe)
        for event, safe in q.replies.items()
    )


def crosscheck(actor, p):
    v = p.root
    stats = Counter()
    seen = set()
    stats["conflicts"] = int(p.old.covered != p.old.upper)
    stats["new_conflicts"] = int(p.new.covered != p.new.upper)
    for seed in (138, 13801):
        for row in plan.worlds(actor, v, seed):
            a, b = plan.routes(v, [row], [p.old.move, p.new.move])
            if seed == 138:
                seen.add(tuple(row))
                stats["fit"] += int(covers(p.new, b))
            else:
                stats["draws"] += 1
                stats["old_upper"] += a.upper
                stats["new_upper"] += b.upper
                success = int(covers(p.new, b))
                stats["certified"] += success
                if tuple(row) not in seen:
                    stats["novel"] += 1
                    stats["novel_old"] += a.upper
                    stats["novel_new"] += b.upper
                    stats["novel_safe"] += success
    if stats["fit"] != p.new.covered.bit_count():
        raise ValueError("stored responses fail independent single-army check")
    return stats


def replay(h, row):
    if not row["plans"]:
        if row["score"] != row["base"] or "suffix" in row:
            raise ValueError("unexplained change")
        return h
    t = row["plans"][0]["at"]
    if h[t][1:3] != row["plans"][0]["old"]:
        raise ValueError("changed baseline")
    return h[:t] + row["suffix"]


def audit(actor, own, first, line, row, wide):
    tally = Counter()
    due = -1
    callbacks = iter(row.get("follow", []))
    for change in row["plans"]:
        t = change["at"]
        if t <= due or line[t][1:3] != change["move"]:
            raise ValueError("overlapping plans or wrong move")
        v = observation(own, first, line, t)
        p = plan.propose(actor, v, tuple(change["old"]), wide=wide)
        if not p or json.loads(json.dumps(trial.describe(p))) != change:
            raise ValueError("different proposal")
        if row.get("veto") and plan.refuted(p):
            raise ValueError("follow-up forced a loss")
        tally.update(crosscheck(actor, p))
        tally[p.cause] += 1
        due = t + 2
        if due < len(line):
            obs = tuple(map(tuple, line[t:due]))
            n, old, new = next(callbacks)
            u = observation(own, first, line, due)
            if (
                n != due
                or line[n][1:3] != new
                or tuple(new) != plan.follow(actor, u, tuple(old), p)
            ):
                raise ValueError("changed continuation")
            tally["follow"] += 1
            tally["seen"] += int(obs in p.new.replies)
            tally["overrides"] += int(old != new)
        if len(line) <= t + 4 and not row["score"]:
            tally["short_loss"] += 1
    if next(callbacks, None) is not None:
        raise ValueError("extra continuation")
    return tally


def records(runs, tree, weights, files):
    if bool(weights) != bool(tree):
        raise ValueError("supply both control inputs")
    net = trial.policy(weights) if weights else None
    sources = [report.feed(path) for path in files]
    for (job, raw), *rows in zip(trial.jobs(runs, tree), *sources, strict=True):
        group, i, _, _r = job
        h, base, key = trial.control(job, raw, net)
        if any(
            (q["group"], q["game"], q["key"], q["base"]) != (group, i, key, base)
            for q in rows
        ):
            raise ValueError("misaligned variant")
        yield job, h, base, rows


@torch.no_grad()
def run(output, runs, tree, weights, wide, narrow):
    trial.arena.search.setup()
    actor = trial.search.pe.controller("119").actor
    labels = ["control", "wide"] + (["narrow"] if narrow else [])
    data = {k: [] for k in labels}
    totals = {k: Counter() for k in labels}
    changed = []
    files = [wide, narrow] if narrow else [wide]
    for job, h, base, rows in records(runs, tree, weights, files):
        g, i, _, r = job
        b, first = r["board"], r["first"]
        scores = []
        for label, row in zip(labels, [None, *rows], strict=True):
            stats = totals[label]
            line = h if row is None else replay(h, row)
            y, reason, delay = outcome(b, first, line)
            if y != (base if row is None else row["score"]):
                raise ValueError("wrong score")
            data[label].append(y)
            stats[reason] += 1
            stats["rail"] += report.rail_loss(private_setup(b, 0), first, line)
            if delay:
                stats[delay] += 1
            scores.append((y, reason, len(line)))
            if row and row["plans"]:
                stats["active"] += 1
                stats.update(
                    audit(actor, private_setup(b, 0), first, line, row, label == "wide")
                )
        if any(q["plans"] for q in rows):
            changed.append([g, i, scores])
            print("change", g, i, scores, flush=True)
    summary = trial.arena.replan_eval.summary
    result = {
        k: {**totals[k], **summary(ys, data["control"], 4)} for k, ys in data.items()
    }
    if narrow:
        result["vs_narrow"] = summary(data["wide"], data["narrow"], 4)
    print(result, flush=True)
    with output.open("x") as f:
        json.dump(
            {"scores": result, "games": len(data["control"]), "changed": changed},
            f,
            indent=2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--run", dest="runs", nargs=2, action="append", required=True)
    p.add_argument("--wide", type=Path, required=True)
    p.add_argument("--narrow", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--tree", type=Path)
    run(**vars(p.parse_args()))
