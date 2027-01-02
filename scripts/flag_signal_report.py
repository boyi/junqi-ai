"""Score frozen forecasts and single interventions by opening family."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from junqi.search import before_probe
from scripts import flag_signal_fit as fit
from scripts.flag_location_mixture import left
from scripts.flag_signal_guard import load
from scripts.flag_signal_rows import opportunity


def read(path):
    with path.open() as src:
        return list(map(json.loads, src))


def paired(games, rows):
    """Match by opening and initiative. Count exactly identical observed prefixes."""
    pending = {}
    counts = Counter()
    for g, r in zip(games, rows, strict=True):
        if g["key"] != r["key"]:
            raise ValueError("opening and decision do not match")
        key = tuple(g["key"])
        if key[-1] == 0:
            pending[key[:-1]] = g, r
            continue
        if key[:-1] not in pending:
            continue
        a, t = pending.pop(key[:-1])
        if a["board"][30:] != g["board"][30:] or r["flag"] == t["flag"]:
            raise ValueError("not a matched flag swap")
        if a["events"][: t["ply"]] == g["events"][: r["ply"]]:
            if any(t[k] != r[k] for k in ("x", "signal", "old", "plan")):
                raise ValueError("same private input changed prediction or decision")
            counts["same"] += 1
            counts["confident"] += int(abs(r["p"] - 0.5) > 0.4)
        else:
            change = (r["p"] - t["p"]) * (1 if r["flag"] == 1 else -1)
            counts["towards" if change > 0 else "away" if change < 0 else "tie"] += 1
    return counts


def metrics(rows, model, cover):
    errors = defaultdict(list)
    for r in rows:
        for mode in ("186", "flat", *fit.MODES):
            p = left(cover, r) if mode == "186" else fit.probability(model, r, mode)
            errors[mode].append((p - (r["flag"] == 1)) ** 2)
    print(len(rows), {k: round(float(np.mean(x)), 5) for k, x in errors.items()})


def interval(values):
    # Cluster by deployment, not by decisions or physical rotations. Each
    # family contributes its count and paired difference to a ratio of sums.
    stats = np.array(list(values.values()))
    rng = np.random.default_rng(187)
    sample = stats[rng.integers(len(stats), size=(4000, len(stats)))].sum(axis=1)
    return np.quantile(
        sample[:, 1:] / sample[:, 0, None], (0.025, 0.975), axis=0
    ).round(5)


def report(games, rows, checks, model, cover):
    extra = {}
    stats = defaultdict(lambda: np.zeros(3))
    raw, guarded = Counter(), Counter()
    for r, c in zip(rows, checks, strict=True):
        k = tuple(r["key"])
        if r["key"] != c["key"] or k in extra:
            raise ValueError("unmatched or duplicate decision")
        plan = c["plan"]
        m = fit.action(model, r, model["mode"], model["margin"])
        if m != (plan["new"] if plan else r["old"]):
            raise ValueError("inconsistent masked choice")
        r["p"] = fit.probability(model, r, model["mode"])
        r["plan"] = plan
        extra[k] = r
        if k[0] == "archive":
            continue
        gain = fit.delta(r, m)
        accepted = plan and plan["accepted"]
        if plan:
            raw[gain] += 1
        if accepted:
            guarded[gain] += 1
        y = r["flag"] == 1
        change = (r["p"] - y) ** 2 - (fit.probability(model, r, "static") - y) ** 2
        stats[k[:3]] += (1, change, gain if accepted else 0)
    metrics(rows, model, cover)
    for style in sorted({r["key"][1] for r in rows}):
        print(style, end=" ")
        metrics([r for r in rows if r["key"][1] == style], model, cover)
    if stats:
        matched = [g for g in games if tuple(g["key"]) in extra]
        print("twins", paired(matched, rows))
        print("raw", raw, "guarded", guarded)
        print(
            "95% cluster intervals, Brier and guarded points per opportunity",
            interval(stats),
        )
    else:
        metrics([r for r in rows if r["key"][1] in ("184", "184b")], model, cover)
        metrics(
            [r for r in rows if r["key"][1] not in ("182", "184", "184b")], model, cover
        )


def kind(v, old, new):
    """Diagnose recommendations using the prior contact safety test from 186."""
    if old[1] not in (1, 3):
        return "attack"
    if old[0] == new[0]:
        return "move_attacker"
    if v.board[new[1]] >= 0:
        return "quiet"
    if new[1] in (1, 3):
        return "switch_hq"
    if not before_probe.protect(v, new):
        return "unsafe_contact"
    return "other_contact"


def review(games, rows, checks, played):
    """Use full search scores on archives. Never report proxy rollouts as search."""
    scores = {tuple(r["key"]): r for r in played}
    by_key = {tuple(r["key"]): r for r in rows}
    source = {tuple(g["key"]): g for g in games}
    reasons = Counter()
    for item in checks:
        plan = item["plan"]
        if not plan or not plan["accepted"]:
            continue
        key = tuple(item["key"])
        v, old = opportunity(source[key])
        if list(old) != plan["old"]:
            raise ValueError("different reference")
        label = kind(v, old, tuple(plan["new"]))
        if key[0] == "archive":
            if not played:
                continue
            r = scores[key]
            if "ply" not in r:
                reasons["pending", 0] += 1
                continue
            gain = r["score"] - r["base"]
        else:
            gain = fit.delta(by_key[key], plan["new"])
        reasons[label, gain] += 1
    print("changes", reasons)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("games", type=Path)
    p.add_argument("rows", type=Path)
    p.add_argument("checks", type=Path)
    p.add_argument("--played", type=Path)
    a = p.parse_args()
    rows = [r for r in read(a.rows) if r["key"][0] not in ("train", "dev")]
    cover = json.loads(Path("configs/cover186.json").read_text())
    checks = read(a.checks)
    games = read(a.games)
    report(games, rows, checks, load(), cover)
    played = []
    if a.played:
        played = read(a.played)
        if [r["key"] for r in played] != [
            r["key"] for r in checks if r["plan"] and r["plan"]["accepted"]
        ]:
            raise ValueError("incomplete full games")
        print(
            "search", Counter((r.get("missed"), r["score"] - r["base"]) for r in played)
        )
    review(games, rows, checks, played)
