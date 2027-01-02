"""Re-adjudicate the counterfactuals, fit only on early cohorts, score by block."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models import assignment as value
from junqi.search import assignment, strike
from scripts import assignment_trial as trial
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts import strike_trial
from scripts.replan_eval import summary
from scripts.strike_report import trace


def fit(details):
    if {d["key"][0] for d in details} != set(trial.SPLITS["train"]):
        raise ValueError("expected training batches only")
    x = torch.tensor([d["x"] for d in details], dtype=torch.float64)
    y = torch.tensor([d["delta"] for d in details], dtype=torch.float64)
    penalty = torch.eye(x.shape[1], dtype=x.dtype) * 16
    weights = torch.linalg.solve(x.T @ x + penalty, x.T @ y)
    return value.Model(tuple(round(w * value.SCALE) for w in weights.tolist()))


def reply(own, f, line, k, reserve, extra):
    """Classify the first reply on the branch with more targets."""
    if k + 1 >= len(line):
        return "end"
    _, src, dest, outcome, *_ = line[k + 1]
    if dest == reserve:
        return "hit" if src in extra else "third"
    # A quiet move onto a vacated square is not an attack on the lost piece.
    if src in extra and outcome in (2, 3):
        return "destroyed"
    if len(line) == k + 2:
        return "end"
    v = reconstruct(own, 0, f, line[: k + 2])
    if src in extra:
        return "moved" if (reserve, dest) in v.actions else "escaped"
    if not any((reserve, j) in v.actions for j in extra):
        return "cut"
    i, j = line[k + 2][1:3]
    return "used" if i == reserve and j in extra else "passed"


def check(g, row, base, model, verify=False):
    key = [g[n] for n in ("group", "game", "side", "first")]
    if row["key"] != key or row["base"] != g["score"]:
        raise ValueError("different control")
    b, h, f = g["board"], g["events"], g["first"]
    own = private_setup(b, 0)
    possible = list(trial.offers(own, f, h))
    if verify and possible:
        actual = (row["ply"], row["kind"]) if "ply" in row else None
        expected = strike_trial.audit(
            assignment.Player(base, "both"), own, f, h, possible
        )
        if actual != expected:
            raise ValueError("wrong opportunity or plan")
    if "ply" not in row:
        if (
            bool(possible) != row.get("blocked", False)
            or row["score"] != g["score"]
            or "suffix" in row
            or "kind" in row
        ):
            raise ValueError("missing intervention")
        return
    k = row["ply"]
    if row.get("blocked") or not 0 <= k < len(h) or not row["suffix"]:
        raise ValueError("invalid fork")
    m = tuple(h[k][1:3])
    alt, kind = tuple(row["suffix"][0][1:3]), row["kind"]
    if (k, alt, kind) not in possible:
        raise ValueError("unexpected swap")
    v = reconstruct(own, 0, f, h[:k])
    x = value.features(base.actor.search, v, m, alt, kind)
    if model is not None:
        player = assignment.Player(base, "value", model)
        take = model.accept(x)
        inputs = list(match.test_views(v, f, h[:k]))
        if len(inputs) != 2:
            raise ValueError("incomplete substitution check")
        match.verify_choice(
            player, inputs, None, (alt if take else m, strike.State(changed=take))
        )
    # Referee labels are computed only after all decisions are frozen.
    new = h[:k] + row["suffix"]
    before = trace(b, f, h, row["base"], k, alt[0])
    after = trace(b, f, new, row["score"], k, m[0])
    extra = assignment.coverage(v, m) ^ assignment.coverage(v, alt)
    line, reserve = (new, m[0]) if kind == "more" else (h, alt[0])
    return {
        "key": key,
        "ply": k,
        "m": m,
        "alt": alt,
        "kind": kind,
        "x": x,
        "delta": row["score"] - row["base"],
        "extra": sorted(extra),
        "reply": reply(own, f, line, k, reserve, extra),
        "before": before,
        "after": after,
    }


def report(rows, details, model):
    print("roles", len(rows), "blocked", sum(r.get("blocked", False) for r in rows))
    print("reply", Counter(d["reply"] for d in details))
    hit = [
        d["after" if d["kind"] == "more" else "before"]["trade"]
        for d in details
        if d["reply"] in ("hit", "third")
    ]
    print("immediate trades", Counter(hit), "small", sum(t <= 6 for t in hit))
    original = [r["base"] for r in rows]
    indices = {tuple(row["key"]): i for i, row in enumerate(rows)}
    for mode in ("more", "less", "value"):
        selected = [
            d
            for d in details
            if (model.accept(d["x"]) if mode == "value" else d["kind"] == mode)
        ]
        scores = original.copy()
        for d in selected:
            scores[indices[tuple(d["key"])]] += d["delta"]
        print(mode, len(selected), summary(scores, original, 8))
        print(
            "first,second",
            [sum(d["delta"] for d in selected if d["key"][3] == f) for f in (0, 1)],
        )
        for when in ("before", "after"):
            traces = [d[when] for d in selected]
            print(
                when,
                Counter(t.get("trade") for t in traces),
                "small",
                sum(t.get("trade", 99) <= 6 for t in traces),
                "active small by 40",
                sum(t["counts"]["low"] for t in traces),
            )
    for d in details:
        print(json.dumps(dict(d, gain=model.gain(d["x"])), separators=(",", ":")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=trial.SPLITS)
    p.add_argument("trial", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--fit", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if (a.split == "train") != bool(a.fit):
        p.error("--fit is required for training and forbidden otherwise")
    games.ev.web.setup()
    base = games.ev.web.player
    model = None if a.fit else value.Model.load()
    with a.trial.open() as data:
        rows = list(map(json.loads, data))
    details = []
    for g, row in zip(trial.roles(a.paths, a.split), rows, strict=True):
        d = check(g, row, base, model, a.verify)
        if d:
            details.append(d)
    if a.fit:
        model = fit(details)
        with a.fit.open("x") as out:
            print(json.dumps(model.weights), file=out)
    report(rows, details, model)
