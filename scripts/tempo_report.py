"""Pair terminal results and measure the opportunity cost of delaying the attack."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import commander_trade as trade
from junqi.search import front_cover, regroup, tempo_cover
from scripts import (
    cost_trial,
    flag_trade_fit,
    handoff_trial,
    redeploy_match,
    regroup_trial,
    riposte_report,
    tempo_check,
)
from scripts import reexposure_games as games
from scripts.replan_eval import summary


def join(g, r):
    if any(r[k] != g[k] for k in cost_trial.KEYS) or r["base"] != g["score"]:
        raise ValueError("different paired control")
    if "decisions" not in r:
        if "score" in r or "suffix" in r:
            raise ValueError("unexpected intervention")
        return
    d = r["decisions"]
    t, m, a = d[0]
    h = g["events"]
    if (
        len(d) > 2
        or not 0 <= t < len(h)
        or h[t][:3] != [0, *m]
        or tuple(m) not in front_cover.FRONT
        or not a
        or not r["suffix"]
        or r["suffix"][0][:4] != [0, *a, 0]
    ):
        raise ValueError("invalid first change")
    line = h[:t] + r["suffix"]
    redeploy_match.score(g, line, r["score"])
    if len(d) == 2:
        k, old, new = d[1]
        if (
            not t < k < min(t + regroup.WINDOW, len(line))
            or regroup.track(*m, line[t:k]) != tuple(old)
            or line[k][:3] != [0, *(new or old)]
            or (new and line[k][3])
        ):
            raise ValueError("invalid repeat")
    return line


def past(g, r):
    """Translate the 167-169 development arm, including its verified retry."""
    if g["group"] not in flag_trade_fit.VALID:
        raise ValueError("expected an older trial")
    if "move" not in r:
        if r["follow"] != r["base"]:
            raise ValueError("missing change")
        return r
    t = r["t"]
    line = redeploy_match.trajectory(g, r, tuple(r["move"]))
    choices = [(t, r["original"], r["move"])]
    if "retry" in r:
        k = r["retry"]
        m = regroup.track(*r["original"], line[t:k])
        choices.append((k, m, r.get("second")))
    return dict(r, decisions=choices, score=r["follow"], suffix=line[t:])


@torch.no_grad()
def evaluate(g, r, risk, model):
    line = join(g, r)
    info = {k: r[k] for k in cost_trial.KEYS}
    info.update(base=r["base"], wait=r["base"], selective=r["base"], covered=r["base"])
    if not line:
        return info
    choices = r["decisions"]
    t, m, a = choices[0]
    m, a = tuple(m), tuple(a)
    b, f, h = g["board"], g["first"], g["events"]
    v = reconstruct(private_setup(b, 0), 0, f, h[:t])
    rank = v.board[m[0]]
    base = games.ev.web.player
    q = front_cover.offer(base, risk, v, m)
    if not q or regroup.develop(base, v, m) != a:
        raise ValueError("not the frozen development")
    p = (
        trade.estimate(model, trade.features(base.actor.search, v, m))
        if rank == 9
        else None
    )
    veto = p is not None and p >= 0.5
    # A veto consumes the only offer. With no pending plan the whole control
    # trajectory follows. Otherwise the original continuation applies exactly.
    if rank == 9:
        w = None if veto else regroup.Watch(v, m, a)
        regroup_trial.verify(
            trade.Player(base, risk, model),
            v,
            f,
            h[:t],
            None,
            (m if veto else a, regroup.State(decided=True, watch=w)),
        )
    dangers = sorted(tempo_cover.hazards(v, a))
    if v.board[a[0]] in (7, 8, 10):
        watch = None if dangers else regroup.Watch(v, m, a)
        regroup_trial.verify(
            tempo_cover.Player(base, risk),
            v,
            f,
            h[:t],
            None,
            (m if dangers else a, regroup.State(decided=True, watch=watch)),
        )
    info.update(
        dangers=dangers,
        unsafe=bool(dangers),
        developed=v.board[a[0]],
        covered=r["base"] if dangers else r["score"],
        wait=r["score"],
        selective=r["base"] if veto else r["score"],
        rank=rank,
        t=t,
        decisions=choices,
        p=p,
        veto=veto,
        again=bool(len(choices) == 2 and choices[1][2]),
    )
    # Referee labels are joined only after both decisions.
    if rank == 9:
        info["reveal"] = flag_trade_fit.revealed(
            h[t], h[t + 1] if t + 1 < len(h) else None
        )
    reply = line[t + 1] if t + 1 < len(line) else None
    info["hit"] = bool(reply and reply[2] == a[1] and reply[3] in (1, 3))
    info["direct"] = riposte_report.stats(b, f, h, t, m)
    info["delay"] = riposte_report.stats(b, f, line, t, m)
    return info


def report(data, width):
    changes = [x for x in data if "rank" in x]
    print(
        "roles",
        len(data),
        "changed",
        len(changes),
        "second",
        sum(x["again"] for x in changes),
    )
    for name in ("base", "wait", "selective", "covered"):
        s = [r[name] for r in data]
        print(name, Counter(s), summary(s, [r["base"] for r in data], width))
    for key in ("selective", "covered"):
        print(
            key,
            "vs wait",
            summary([x[key] for x in data], [x["wait"] for x in data], width),
        )
    for key in ("direct", "delay"):
        c = Counter()
        for x in changes:
            c.update(x[key])
        print(key, dict(c))
    for key in ("rank", "reveal", "veto", "first", "side", "unsafe", "hit"):
        for label in dict.fromkeys(x[key] for x in changes if key in x):
            rows = [x for x in changes if key in x and x[key] == label]
            print(
                key, label, len(rows), "delta", sum(x["wait"] - x["base"] for x in rows)
            )
    print(
        "flagged vs immediate loss", Counter((x["unsafe"], x["hit"]) for x in changes)
    )
    for r in changes:
        print(json.dumps(r, separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("risk", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("controls", type=Path, nargs="+")
    p.add_argument("--past", action="store_true")
    a = p.parse_args()
    games.ev.web.setup()
    risk = tempo_check.frozen(a.risk)
    model = json.loads(a.model.read_text())
    source = handoff_trial.source if a.past else tempo_check.source
    with a.trial.open() as f:
        data = [
            evaluate(g, past(g, r) if a.past else r, risk, model)
            for g, r in zip(source(a.controls), map(json.loads, f), strict=True)
        ]
    report(data, 8 if a.past or len(a.controls) == 1 else 4)
