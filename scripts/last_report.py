"""Paired, block-level scores and postgame labels for actual divergences only."""

import argparse
import json
from collections import Counter
from pathlib import Path

from junqi._engine import moves

from junqi.envs.game import CAMPS, private_setup, reconstruct
from junqi.search import last_bomb as bomb
from junqi.search.guard import after
from scripts import cost_trial, last_audit
from scripts import reexposure_match as match
from scripts.replan_eval import summary


def contact(v, old, new):
    if (
        old not in v.actions
        or not bomb.eligible(v.board, old)
        or new not in v.actions
        or new[0] != old[0]
        or new[1] not in CAMPS
        or v.board[new[1]]
    ):
        raise ValueError("invalid bomb move")
    return (new[1], old[1]) in moves(after(list(v.board), *new), 0)


def result(g, row, mode):
    if any(row[k] != g[k] for k in cost_trial.KEYS):
        raise ValueError("misaligned games")
    path, score = cost_trial.line(g, row)
    edits = row.get("edits", [])
    if not edits:
        return path, score, 0
    own = private_setup(g["board"], 0)
    contacts = 0
    for t, old, new in edits:
        v = reconstruct(own, 0, g["first"], path[:t])
        contacts += contact(v, tuple(old), tuple(new))
        if mode == "covered" and bomb.exits(v, tuple(old), tuple(new)):
            raise ValueError("uncovered capture")
    if mode != "retreat" and contacts != len(edits):
        raise ValueError("lost contact")
    return path, score, contacts


def labels(b, f, h, t, top, score):
    a = last_audit.attacks(b, f, h, t, top)
    a["points"] += score
    r = last_audit.depletion(b, f, h)
    if not r:
        a["unused"] += 1
        return a
    if r["t"] < t:
        raise ValueError("already spent")
    a["passive" if r["passive"] else "active"] += 1
    a["small"] += r["victim"] <= 4
    a["marshal"] += r["victim"] == 9
    a["unmatched_at_trade"] += r["unmatched"]
    a["spent_by_next_turn"] += r["t"] <= t + 2
    return a


def describe(g, row, mode, total):
    path, score, contacts = result(g, row, mode)
    edits = row.get("edits", [])
    total["counts"]["blocked"] += row.get("blocked", False)
    if edits:
        b, f, h = g["board"], g["first"], g["events"]
        t, old, new = edits[0]
        r = last_audit.depletion(b, f, h)
        if not r or r["passive"] or r["t"] != t:
            raise ValueError("wrong exchange")
        total["counts"].update(
            changed=1, moves=len(edits), contact=contacts, known=int(r["known"])
        )
        for key, line, y in (("base", h, g["score"]), ("alternative", path, score)):
            total[key].update(labels(b, f, line, t, r["top"], y))
        total["games"].append(
            [
                g["game"],
                g["side"],
                t + 1,
                old,
                new,
                r["victim"],
                r["remaining"],
                r["top"],
                g["score"],
                score,
                len(h),
                len(path),
            ]
        )
    return score


def report(source, path, *, original=False):
    modes = bomb.MODES if original else (*bomb.MODES, "covered")
    totals = {
        mode: {
            "base": Counter(),
            "alternative": Counter(),
            "counts": Counter(),
            "games": [],
        }
        for mode in modes
    }
    scores = {k: [] for k in totals}
    orig = []
    with path.open() as src:
        for (g, _), rows in zip(
            match.source([source]), map(json.loads, src), strict=True
        ):
            if set(rows) != set(totals):
                raise ValueError("missing variants")
            orig.append(g["score"])
            for mode, total in totals.items():
                scores[mode].append(describe(g, rows[mode], mode, total))
    for mode, s in scores.items():
        totals[mode].update(
            delta=summary(s, orig, 8), points=sum(s), results=Counter(s)
        )
    return {"n": len(orig), "reference": Counter(orig), "modes": totals}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--original", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            report(args.source, args.output, original=args.original), sort_keys=True
        )
    )
