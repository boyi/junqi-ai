"""Measure development and a single reconsideration against verified paired controls."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct
from junqi.search import advance140, front_cover, regroup
from junqi.search.evidence import Evidence
from scripts import cost_trial, handoff_trial, riposte_audit, riposte_report
from scripts import reexposure_games as games
from scripts import reexposure_match as match


def jobs(paths, trials):
    with trials.open() as f:
        for g, r in zip(handoff_trial.source(paths), map(json.loads, f), strict=True):
            if any(g[k] != r[k] for k in cost_trial.KEYS):
                raise ValueError("unmatched trial")
            yield g, r


def trace(g, h, t, m, window=regroup.WINDOW):
    """Referee counts repeated strikes, including a further return after a veto."""
    game = Game(g["board"], g["first"])
    v = reconstruct(private_setup(g["board"], 0), 0, g["first"], h[:t])
    defenders = regroup.defenders(v, m)
    for k, e in enumerate(h[: t + window]):
        if k >= t and not e[0] and regroup.track(*m, h[t:k]) == tuple(e[1:3]):
            x = riposte_audit.labels(game.get_global_state()[0], h, k)
            # The initial location of the replying piece is public once it moves.
            old = False
            if x["same"]:
                u = reconstruct(private_setup(g["board"], 0), 0, g["first"], h[:k])
                old = Evidence(u.history).at[h[k + 1][1]] in defenders
            return {"ply": k, "former": old, **x}
        if game.step(tuple(e[1:3])) != e:
            raise ValueError("incorrect trace")
    return {}


def verify(agent, v, f, prefix, before, expected):
    views = list(match.test_views(v, f, prefix))
    if len(views) != 2:
        raise ValueError("missing seat")
    match.verify_choice(agent, views, before, expected)


def replay(g, agent, prefix, move):
    base = games.ev.web.player
    h, score, *_ = games.verified(g["board"], g["first"], lambda: (agent(), base))
    t = len(prefix)
    if h[:t] != prefix or tuple(h[t][1:3]) != move:
        raise ValueError("different live decision")
    return h, score


@torch.no_grad()
def run(job, *, model, mode):
    g, r = job
    camp, item = riposte_report.compare(g, r)
    row = {k: g[k] for k in cost_trial.KEYS}
    row.update(base=g["score"], camp=camp, once=g["score"], follow=g["score"])
    if not item:
        return row
    b, f, t = g["board"], g["first"], item["t"]
    prefix = g["events"][:t]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, prefix)
    m = tuple(item["old"])
    base = games.ev.web.player
    q = front_cover.offer(base, model, v, m)
    if not q or q.camp != tuple(item["new"]) or q.risk != item["risk"]:
        raise ValueError("different trigger")

    def make(follow=True):
        return regroup.Player(base, model, mode, follow)

    bot = make()
    move, state = bot.step(own, 0, f, prefix)
    verify(bot, v, f, prefix, None, (move, state))
    row.update(t=t, original=m, risk=q.risk)
    if move == m:
        if state != regroup.State(decided=True) or mode == "camp":
            raise ValueError("missing choice")
        return row
    if state.watch != regroup.Watch(v, m, move):
        raise ValueError("different watch")
    if mode == "camp":
        if move != q.camp:
            raise ValueError("different camp")
        h, y = prefix + r["suffix"], camp
    else:
        h, y = replay(g, lambda: make(False), prefix, move)
    row.update(move=move, once=y, follow=y, suffix=h[t:], strike=trace(g, h, t, m))
    if mode == "camp" and bool(row["strike"]) != bool(item["retreat"].get("strike")):
        raise ValueError("inconsistent piece tracking")
    for k in range(t + 2, min(len(h), t + regroup.WINDOW), 2):
        if not state.watch:
            break
        old = tuple(h[k][1:3])
        u = reconstruct(own, 0, f, h[:k])
        due = state.watch.due(u)
        a, post = bot.step(own, 0, f, h[:k], state)
        # The public retry still counts as a strike when 140 takes over.
        if old == due and post.base == advance140.State():
            verify(bot, u, f, h[:k], state, (a, post))
            z = regroup.assess(base, model, state.watch, u, old)
            row.update(retry=k, still=sorted(z.still), later=z.risk)
            if a != old:
                if a != z.move or post != regroup.State(decided=True):
                    raise ValueError("different response")
                alt, score = replay(g, make, h[:k], a)
                row.update(
                    second=a, follow=score, rest=alt[k:], delayed=trace(g, alt, t, m)
                )
            break
        if a != old:
            raise ValueError("spurious change")
        state = post
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("camp", "develop"))
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("trials", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    head = json.loads(a.policy.read_text())["full"]
    games.write(
        a.output,
        a.workers,
        partial(run, model=head, mode=a.mode),
        jobs(a.paths, a.trials),
    )
