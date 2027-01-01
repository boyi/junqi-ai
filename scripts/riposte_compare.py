"""Compare the first attack and fallback on fresh hypothetical armies."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import crossfire, front_cover
from junqi.search.handoff import State
from scripts import cost_trial, handoff_trial, riposte_report
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.replan_eval import summary


def jobs(paths, trial):
    with trial.open() as f:
        for g, r in zip(handoff_trial.source(paths), map(json.loads, f), strict=True):
            if any(g[k] != r[k] for k in cost_trial.KEYS):
                raise ValueError("different game")
            if not r.get("edits"):
                continue
            ((t, m, a),) = r["edits"]
            if not 0 <= t < len(g["events"]) or g["events"][t][1:3] != m:
                raise ValueError("invalid prefix")
            # The worker receives neither the real layout nor the subsequent events.
            yield (
                [g[k] for k in cost_trial.KEYS],
                private_setup(g["board"], 0),
                g["first"],
                g["events"][:t],
                tuple(m),
                tuple(a),
            )


@torch.no_grad()
def run(job, *, model):
    key, own, f, h, m, a = job
    base = games.ev.web.player
    v = reconstruct(own, 0, f, h)
    q = front_cover.offer(base, model, v, m)
    if not q or q.camp != a:
        raise ValueError("missing proposal")
    z = crossfire.forecast(base, v, q)
    if key[0] == "168":
        expected = crossfire.choices(z)

        class Audit(crossfire.Player):
            def decisions(self, view, offer):
                if (view, offer) != (v, q):
                    raise ValueError("different decision")
                values = super().decisions(view, offer)
                if values != expected:
                    raise ValueError("different selectors")
                return values

        args = list(match.test_views(v, f, h))
        if len(args) != 2:
            raise ValueError("missing seat")
        match.verify_choice(
            Audit(base, model, "balance"),
            args,
            None,
            (a if expected["balance"] else m, State(decided=True)),
        )
    return {"key": key, "t": len(h), "attack": m, "camp": a, "z": z}


def evaluate(pairs, forecast):
    base = []
    scores = {name: [] for name in crossfire.MODES}
    count = {name: 0 for name in crossfire.MODES}
    details = []
    for g, r in pairs:
        points, item = riposte_report.compare(g, r)
        base.append(g["score"])
        selected = {}
        if item:
            row = next(forecast, None)
            if not row or any(
                row[k] != item[v]
                for k, v in (
                    ("key", "key"),
                    ("t", "t"),
                    ("attack", "old"),
                    ("camp", "new"),
                )
            ):
                raise ValueError("unmatched forecast")
            z = row["z"]
            selected = crossfire.choices(z)
            details.append(dict(item, z=z, selected=selected))
        for name, values in scores.items():
            use = bool(item and selected[name])
            values.append(points if use else g["score"])
            count[name] += int(use)
    if next(forecast, None) is not None:
        raise ValueError("extra forecast")
    return {
        "roles": len(base),
        "forks": details,
        "policies": {
            k: {"edits": count[k], "points": sum(y), "effect": summary(y, base, 8)}
            for k, y in scores.items()
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("heads", type=Path)
    p.add_argument("trial", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    head = json.loads(a.heads.read_text())["full"]
    games.write(a.output, a.workers, partial(run, model=head), jobs(a.paths, a.trial))
    with a.output.open() as f, a.trial.open() as r:
        pairs = zip(handoff_trial.source(a.paths), map(json.loads, r), strict=True)
        print(json.dumps(evaluate(pairs, map(json.loads, f)), allow_nan=False))
