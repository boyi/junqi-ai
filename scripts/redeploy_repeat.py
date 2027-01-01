"""Test keeping the watch active, also counting attacks after it expires."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import interpose, regroup
from scripts import cost_trial, handoff_trial, redeploy_match, regroup_trial
from scripts import reexposure_games as games
from scripts.replan_eval import summary


def jobs(paths, trial):
    with trial.open() as f:
        for g, r in zip(handoff_trial.source(paths), map(json.loads, f), strict=True):
            if any(g[k] != r[k] for k in cost_trial.KEYS) or r["base"] != g["score"]:
                raise ValueError("different role")
            yield g, r


def replay_tail(g, make, t, k, a, watch, h):
    line, y = regroup_trial.replay(g, make, h[:k], a)
    # Recreate the last decision from the live line, including further vetoes.
    state = regroup.State(decided=True, watch=watch)
    own = private_setup(g["board"], 0)
    first = g["first"]
    bot = make()
    changes = []
    for j in range(k, min(t + regroup.WINDOW, len(line)), 2):
        if not state.watch:
            break
        u = reconstruct(own, 0, first, line[:j])
        m, post = bot.step(own, 0, first, line[:j], state)
        if list(m) != line[j][1:3]:
            raise ValueError("different live follow-through")
        due = state.watch.due(u)
        if due:
            old, _ = bot.base.step(own, 0, first, line[:j], state.base)
            if due == old and m != old:
                regroup_trial.verify(bot, u, first, line[:j], state, (m, post))
                changes.append(j)
        state = post
    if not changes or changes[0] != k:
        raise ValueError("missing renewal")
    return line, y, changes


def careful(g, r, path, model, mode, v, w):
    """A declined first or second move recovers the first or second control."""
    t = r["t"]
    f = g["first"]

    def make():
        return interpose.Careful(games.ev.web.player, model, mode)

    if interpose.veto(v, tuple(r["move"])):
        k, expected, u, before = t, g["events"], v, None
    elif "second" in r:
        k = r["retry"]
        u = reconstruct(private_setup(g["board"], 0), 0, f, path[:k])
        if not interpose.veto(u, tuple(r["second"])):
            return {}
        expected, before = path, regroup.State(decided=True, watch=w)
    else:
        return {}
    m = tuple(expected[k][1:3])
    regroup_trial.verify(
        make(), u, f, expected[:k], before, (m, regroup.State(decided=True))
    )
    line, y = regroup_trial.replay(g, make, expected[:k], m)
    if line != expected:
        raise ValueError("unexpected veto continuation")
    return {"veto": k, "careful": y}


@torch.no_grad()
def run(job, *, model, mode):
    g, r = job
    out = {k: g[k] for k in cost_trial.KEYS}
    out.update(
        base=g["score"],
        once=r["once"],
        follow=r["follow"],
        keep=r["follow"],
        careful=r["follow"],
    )
    if "move" not in r:
        if r["once"] != g["score"] or r["follow"] != g["score"]:
            raise ValueError("unexpected score")
        return out
    t = r["t"]
    m = tuple(r["original"])
    path = g["events"][:t] + r["suffix"]
    h = redeploy_match.trajectory(g, r, tuple(r["move"]))

    def trace(line):
        return regroup_trial.trace(g, line, t, m, window=24)

    before, after = trace(path), trace(h)
    out.update(t=t, once_attack=before, follow_attack=after, keep_attack=after)
    own = private_setup(g["board"], 0)
    f = g["first"]
    v = reconstruct(own, 0, f, h[:t])
    w = regroup.Watch(v, m, tuple(r["move"]))
    out.update(careful(g, r, path, model, mode, v, w))
    if "second" not in r or not after or after["ply"] >= t + regroup.WINDOW:
        return out

    def make():
        return regroup.Persistent(games.ev.web.player, model, mode)

    bot = make()
    # The preceding screened veto left 140 without an active plan.
    state = regroup.State(decided=True, watch=w)
    for k in range(r["retry"] + 2, after["ply"] + 1, 2):
        if not state.watch:
            break
        a, post = bot.step(own, 0, f, h[:k], state)
        if list(a) != h[k][1:3]:
            if k != after["ply"]:
                raise ValueError("early divergence")
            line, y, edits = replay_tail(g, make, t, k, a, w, h)
            out.update(keep=y, keep_attack=trace(line), edits=edits)
            break
        state = post
    return out


def report(rows):
    print(
        "roles",
        len(rows),
        "additional vetoes",
        Counter(len(r["edits"]) for r in rows if "edits" in r),
    )
    print(
        "veto",
        sum("veto" in r for r in rows),
        summary([r["careful"] for r in rows], [r["follow"] for r in rows], 8),
    )
    for key in ("once", "follow", "keep"):
        a = [r[key] for r in rows]
        print(key, sum(a), summary(a, [r["base"] for r in rows], 8))
        if key != "once":
            print(
                "increment",
                summary(
                    a, [r["once" if key == "follow" else "follow"] for r in rows], 8
                ),
            )
        for window in (12, 24):
            stats = Counter()
            for r in rows:
                y = r.get(key + "_attack")
                if y and y["ply"] < r["t"] + window:
                    stats.update(
                        strikes=1,
                        former=int(y["former"]),
                        same=int(y["same"]),
                        bad=int(y["bad"]),
                    )
            print(window, dict(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("camp", "develop"))
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    head = json.loads(a.policy.read_text())["full"]
    games.write(
        a.output,
        a.workers,
        partial(run, model=head, mode=a.mode),
        jobs(a.paths, a.trial),
    )
    with a.output.open() as f:
        report(list(map(json.loads, f)))
