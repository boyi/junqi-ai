"""Diagnose the B1 choice before and after B4-B3, without the recorded enemy army."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models.engagement import posterior
from junqi.search import paired_reserve as policy
from junqi.search.evidence import ORIGINS, Evidence
from junqi.search.sampling import supported
from scripts import active_eval as ev
from scripts.entry_pairs import Branch


def draws(base, v):
    for seed in range(15001, 15005):
        yield from policy.sample(base.actor, base.base.nets, v, seed=seed)


def forecast(base, own, f, h, move):
    root = reconstruct(own, 0, f, h)
    source = Evidence(root.history).at[8]
    step = policy.policy(base.actor)
    for b in draws(base, root):
        a, z = [Branch(b, f, h, move, s) for s in (0, 1)]
        if not (a.live() and z.live()) or a.decision() != z.decision():
            raise ValueError("different opposing observations")
        for branch in (a, z):
            m, _ = step(branch.decision(), 1, policy.DEPTH, False, False)
            branch.step(m)
        if a.line != z.line:
            raise ValueError("different replies")
        yield tuple(a.line[-1][1:3]), -b[source]


def explain(base, own, f, h):
    """Trace the frozen ranker on this move in this single-process diagnostic."""
    from unittest.mock import patch

    from junqi.search import advantage

    view = reconstruct(own, 0, f, h)
    original = advantage.reconsider
    batches = advantage.features
    logged = []

    def detail(actor, v, e, pred, dist, actions, tag):
        x = batches(actor, v, e, pred, dist, actions, tag)
        if x is not None and v == view:
            weights, margin = actor.search.advantage
            contrib = [round(a * b, 5) for a, b in zip(weights, x, strict=True)]
            print(
                tag,
                "margin",
                margin,
                "score",
                round(advantage.score(weights, x), 5),
                "features",
                x,
                "contributions",
                contrib,
            )
        return x

    def trace(actor, v, e, pred, guard, dist, *args, **kwargs):
        out = original(actor, v, e, pred, guard, dist, *args, **kwargs)
        if v == view:
            logged.append(
                (v.actions[dist.index(max(dist))], v.actions[out.index(max(out))])
            )
        return out

    with (
        patch.object(advantage, "reconsider", trace),
        patch.object(advantage, "features", detail),
    ):
        move = base.step(own, 0, f, h, None)[0]
    if base.step(own, 0, f, h, None)[0] != move:
        raise ValueError("instrumentation changed decision")
    print("ranking and final", logged, move)


def ablate(base, own, f, h, full):
    """Remove the two-way reranker on this view only. Referee data stays outside the actor."""
    from unittest.mock import patch

    from junqi.search import advantage
    from scripts.horizon_eval import rows

    (g,) = (g for g, _ in rows(full) if (g["group"], g["game"]) == ("152", 114))
    b = g["board"]
    if g["first"] != f or private_setup(b, 0) != own or g["events"][: len(h)] != h:
        raise ValueError("different archive")
    view = reconstruct(own, 0, f, h)
    original = advantage.reconsider

    def bypass(actor, u, e, pred, guard, dist, *args, **kw):
        if u == view:
            return dist
        return original(actor, u, e, pred, guard, dist, *args, **kw)

    with patch.object(advantage, "reconsider", bypass):
        line, y = ev.arena.play(base, b, f, 0, prefix=h)
        if (
            ev.arena.play(base, b, f, 1, prefix=h) != (line, y)
            or ev.arena.result(b, f, line) != y
        ):
            raise ValueError("ablation changed with seat")
    print("without this reranking", line[len(h)][1:3], len(line), y)


@torch.no_grad()
def run(full):
    case = Path(__file__).resolve().parents[1] / "tests/trade_114.json"
    data = json.loads(case.read_text())
    own, f, h = [0] * 30 + data["own"], data["first"], data["events"]
    ev.web.setup()
    base = ev.web.player
    explain(base, own, f, h)
    if full:
        ablate(base, own, f, h, full)
    rows = list(forecast(base, own, f, h[:-2], tuple(h[-2][1:3])))
    observed = tuple(h[-1][1:3])
    print("sampled B4 ranks", Counter(rank for _, rank in rows))
    print("replies", Counter(m for m, _ in rows))
    print("matched reply", Counter(rank for m, rank in rows if m == observed))
    # Reconstruct the next turn independently. No rejection on future events.
    v = reconstruct(own, 0, f, h)
    e = Evidence(v.history, stable_sampling=True)
    token = e.at[observed[1]]
    options = supported(e)[observed[1]]
    search = base.actor.search
    p = posterior(search, v, e, search.distribution(e, v.history))[
        ORIGINS.index(token)
    ].tolist()
    mass = sum(p[k - 1] for k in options)
    print(
        "posterior after B4-B3", {k: round(p[k - 1] / mass, 4) for k in sorted(options)}
    )
    print("sampled B3 ranks", Counter(-b[token] for b in draws(base, v)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", type=Path)
    run(p.parse_args().full)
