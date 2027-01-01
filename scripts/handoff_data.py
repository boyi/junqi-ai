"""Join by public prefix and action before inspecting any terminal labels."""

import json
from dataclasses import dataclass

from junqi.envs.game import private_setup
from junqi.search import handoff_forecast as forecast
from junqi.search.guard import entrances
from scripts import cost_trial, handoff_features
from scripts import handoff_trial as trial


@dataclass(frozen=True)
class Record:
    key: tuple
    base: float
    alternative: float
    features: dict | None = None
    labels: dict | None = None
    blocked: bool = False


def labels(b, old, new, q):
    """Actual flags and outcomes are used only for scoring, after both paths end."""
    flags = (b.index(12), b.index(-12))
    actual = forecast.outcome(q, new)
    actual["race"] = forecast.race(new, flags) - forecast.race(old, flags)
    for name, events in (("old", old), ("new", new)):
        for s, side in enumerate(("us", "them")):
            t = forecast.progress(events, entrances(flags[1 - s]), s)
            actual[name + "_" + side] = int(t is not None and t <= forecast.DEPTH)
            actual[name + "_" + side + "_flag"] = int(
                events[-1][0] == s and events[-1][3] == 4
            )
    return actual


def join(g, row, stream):
    if any(g[k] != row[k] for k in cost_trial.KEYS):
        raise ValueError("misaligned roles")
    key = (g["group"], g["game"], g["side"])
    line, score = cost_trial.line(g, row)
    h = g["events"]
    candidates = {}
    for t, v, q in handoff_features.offers(private_setup(g["board"], 0), g["first"], h):
        r = next(stream, None)
        if (
            not r
            or tuple(r["key"]) != (*key, t)
            or tuple(r["old"]) != q.old
            or tuple(r["move"]) != q.move
            or set(r["features"]) != set(forecast.NAMES)
        ):
            raise ValueError("wrong forecast")
        candidates[t] = (v, q, r["features"])
    edits = row.get("edits", [])
    if len(edits) > 1 or (bool(candidates) != bool(edits or row.get("blocked"))):
        raise ValueError("inconsistent opportunities")
    if not edits:
        return Record(key, g["score"], score, blocked=bool(candidates)), None
    ((t, x, a),) = edits
    if t not in candidates:
        raise ValueError("unoffered change")
    v, q, features = candidates[t]
    if (tuple(x), tuple(a)) != (q.old, q.move):
        raise ValueError("wrong intervention")
    actual = labels(g["board"], h[t:], line[t:], q)
    return Record((*key, t), g["score"], score, features, actual), (
        v,
        g["first"],
        h[:t],
        q,
    )


def read(paths, trials, features, *, test=False):
    expected = ("167",) if test else trial.OLD
    with trials.open() as a, features.open() as f:
        stream = map(json.loads, f)
        tags = []
        for g, r in zip(trial.source(paths), map(json.loads, a), strict=True):
            if not tags or tags[-1] != g["group"]:
                tags.append(g["group"])
                if tuple(tags) != expected[: len(tags)]:
                    raise ValueError("unexpected cohort")
            yield join(g, r, stream)
        if tuple(tags) != expected or next(stream, None) is not None:
            raise ValueError("incomplete cohorts or extra forecasts")
