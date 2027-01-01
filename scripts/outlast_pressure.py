"""Compare predicted exposure with the opponent's actual quiet restrictions."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from junqi.challenge119 import reverse
from junqi.envs.game import private_setup, reconstruct
from junqi.search import outlast_pressure as pressure
from scripts import outlast_rows as rows
from scripts.replan_eval import summary

ck, ev, policy = rows.ck, rows.ev, rows.policy


def closing(view):
    s = ck.position(view)
    return not any(
        rows.check.certify(s, a, 1, extra=False) is not None for a in view.actions
    )


def build(item):
    game, rec, feat = item
    result = {k: game[k] for k in ("group", "game")}
    if (
        any(r[k] != val for k, val in result.items() for r in (rec, feat))
        or not game["score"] == rec["base"] == feat["base"]
        or rec.get("at") != feat.get("at")
    ):
        raise ValueError("mixed examples")
    if "at" not in feat:
        return result
    t = feat["at"]
    first, h = game["first"], game["events"]
    own = private_setup(game["board"], 0)
    v = reconstruct(own, 0, first, h[:t])
    actor, net = ev.web.player.actor, rows.rival.model
    q = policy.propose(actor, v, tuple(h[t][1:3]))
    if not q or list(q.move) != rec["offer"]["move"]:
        raise ValueError("changed offer")
    pred = pressure.forecast(actor, net, v, q)
    flipped = reconstruct(own[::-1], 1, 1 - first, list(map(reverse, h[:t])))
    if pressure.forecast(actor, net, flipped, q) != pred:
        raise ValueError("seat affected forecast")
    _, b = next(ck.advance(ck.position(v), q.old))
    quiet = {m for m, _ in ck.replies(b) if not b.board[m[1]]}
    expected = {m for m in quiet if closing(pressure.next_view(v, q.old, m))}
    if expected != set(pred.replies):
        raise ValueError("inconsistent quiet reply analysis")
    x = feat["x"]
    if x[0] + pred.mass > 1.00001:
        raise ValueError("overlapping events")
    # Read the realised reply after closing the information set.
    actual = t + 1 < len(h) and tuple(h[t + 1][1:3]) in expected
    if actual and (h[t + 1][3] or not closing(reconstruct(own, 0, first, h[: t + 2]))):
        raise ValueError("incorrect predicted reply")
    result.update(
        at=t,
        mass=pred.mass,
        count=len(expected),
        checked=len(quiet),
        actual=actual,
        use=pressure.intervene(x, pred.mass),
    )
    return result


def report(features, scores):
    base, after, raw = [], [], []
    targets, forecasts = [], []
    for r, p in zip(features, scores, strict=True):
        if (r["group"], r["game"], r.get("at")) != (p["group"], p["game"], p.get("at")):
            raise ValueError("mismatched pressure estimates")
        base.append(r["base"])
        after.append(r["score"] if p.get("use") else r["base"])
        raw.append(
            r["score"] if "x" in r and r["x"][0] + p["mass"] >= 0.25 else r["base"]
        )
        if "x" in r:
            targets.append([r["taken"] or p["actual"], r["depleted"]])
            forecasts.append([r["x"][0], r["x"][0] + p["mass"]])
    print(
        "quiet replies checked, restricting, observed",
        *(sum(r.get(k, 0) for r in scores) for k in ("checked", "count", "actual")),
    )
    if targets:
        print(
            "targets",
            np.sum(targets, axis=0),
            "forecasts",
            np.sum(forecasts, axis=0).round(2),
        )
        print(
            "squared error by target and forecast",
            np.mean(
                (np.asarray(targets)[:, :, None] - np.asarray(forecasts)[:, None, :])
                ** 2,
                axis=0,
            ).round(5),
        )
    print(
        "including quiet",
        sum(
            r.get("mass", 0) + z["x"][0] >= 0.25
            for r, z in zip(scores, features, strict=True)
            if "x" in z
        ),
        summary(raw, base, 4),
    )
    print(
        "with veto", sum(r.get("use", False) for r in scores), summary(after, base, 4)
    )


def run(folder, source, pairs, features, output, workers):
    with (
        source.open() as a,
        pairs.open() as b,
        features.open() as c,
        output.open("x") as out,
        ProcessPoolExecutor(
            workers, initializer=rows.rival.setup, initargs=(folder,)
        ) as pool,
    ):
        data = list(map(json.loads, c))
        jobs = zip(map(json.loads, a), map(json.loads, b), data, strict=True)
        result = []
        for r in pool.map(build, jobs):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            result.append(r)
    report(data, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "source", "pairs", "features", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
