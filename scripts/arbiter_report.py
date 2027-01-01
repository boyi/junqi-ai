"""Bind mask checks to proposals and validate every changed terminal line."""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import arbiter_eval as trial


def load(path):
    with path.open() as src:
        yield from map(json.loads, src)


def masks(path):
    seen = {}
    with path.open() as src:
        rows = [r.strip() for r in src if r.strip()]
    for line in rows[:-1]:
        r = json.loads(line)
        for t, n, changed in r["checked"]:
            key = r["group"], r["game"], t
            if (
                key in seen
                or type(n) is not int
                or not 1 <= n <= 12
                or type(changed) is not bool
            ):
                raise ValueError("invalid remasking audit")
            seen[key] = n, changed
    if not rows or rows[-1] != f"done {len(seen)}":
        raise ValueError("incomplete audit")
    return seen


def validate(g, r, result, verified):
    if (r["group"], r["game"], r["base"]) != (
        result["group"],
        result["game"],
        result["base"],
    ):
        raise ValueError("wrong result key")
    pairs = trial.offers(r)
    permitted = trial.groups(pairs)
    used = set()
    for fork in result["changes"]:
        t = fork["at"]
        key = g["group"], g["game"], t
        if key not in verified or not verified[key][1]:
            raise ValueError("unverified action")
        q = pairs[t]
        old = g["events"][t]
        names = fork["names"]
        if (
            not names
            or used.intersection(names)
            or not any(t == ts[0] and names == group for ts, group in permitted.items())
        ):
            raise ValueError("different selection")
        used.update(names)
        suffix = fork["suffix"]
        if (
            old[0] != 0
            or tuple(old[1:3]) != q.hit
            or old[3] != fork["contact"]
            or old[3] not in (2, 3)
            or not suffix
            or tuple(suffix[0][:4]) != (0, *q.wait, 0)
        ):
            raise ValueError("mismatched intervention")
        if (
            trial.ev.arena.result(g["board"], g["first"], g["events"][:t] + suffix)
            != fork["score"]
        ):
            raise ValueError("bad terminal label")
    # All screened interventions in this experiment fired on the first
    # permitted turn. Fail closed on an omitted or delayed change, even if
    # a future control's pending plan might explain the discrepancy.
    if used != {name for names in permitted.values() for name in names}:
        raise ValueError("missing change or plan veto requiring replay")


def run(screen, results, audit, paths, fresh):
    verified = masks(audit)
    opportunities = set()
    records = []
    stats = {name: Counter() for name in trial.ARMS}
    for (g, r), rec in zip(
        trial.rows(paths, screen, fresh), load(results), strict=True
    ):
        pairs = trial.offers(r)
        for ts in trial.groups(pairs):
            opportunities.update((g["group"], g["game"], t) for t in ts)
        validate(g, r, rec, verified)
        for x in rec["changes"]:
            for name in x["names"]:
                stat = stats[name]
                stat[
                    "non-trading contacts" if x["contact"] == 2 else "mutual contacts"
                ] += 1
                stat["fast losses"] += int(x["score"] == 0 and len(x["suffix"]) <= 4)
                if x["score"] != g["score"]:
                    print(
                        name, g["group"], g["game"], x["at"] + 1, g["score"], x["score"]
                    )
        records.append(rec)
    if opportunities != verified.keys():
        raise ValueError("missing or surplus mask checks")
    print("audit", len(verified), Counter(n for n, _ in verified.values()))
    for k, v in stats.items():
        print(k, dict(v))
    trial.report(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("screen", "results", "audit"):
        p.add_argument(k, type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    subset = p.add_mutually_exclusive_group()
    subset.add_argument("--fresh", action="store_true")
    subset.add_argument("--extra", action="store_const", dest="fresh", const="extra")
    run(**vars(p.parse_args()))
