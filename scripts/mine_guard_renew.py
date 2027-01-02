"""Replay opportunities to reopen a route when a three-turn guard expires."""

import argparse
import json
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import mine_guard as mg
from junqi.search.evidence import Evidence
from scripts import mine_guard_profile as profile
from scripts import mine_guard_rival as rival
from scripts import mine_guard_trial as trial
from scripts.replan_eval import summary


def possible(g, row):
    """Only a third or subsequent decision of a guard can change."""
    if "ply" not in row or len(row["suffix"]) < 5:
        return False
    if row["entries"] != 1:
        return True
    h = g["events"][: row["ply"]] + row["suffix"][:4]
    v = reconstruct(private_setup(g["board"], 0), 0, g["first"], h)
    token = Evidence(v.history[:-4]).at[v.history[-5][2]]
    return bool(mg.release(v, tuple(row["suffix"][4][1:3]), token))


def source(paths, split):
    if split == "rival":
        for g in rival.source(paths):
            yield dict(g, side=0), True
    else:
        for g in trial.roles(paths, split):
            yield g, False


def paired(jobs, rows):
    for (g, other), row in zip(jobs, rows, strict=True):
        if profile.key(g) != row["key"] or row["ref"] != g["score"]:
            raise ValueError("different control")
        yield g, row, other


def run(job):
    g, row, other = job
    if not possible(g, row):
        return row
    result = trial.run(g, opponent=rival.Rival() if other else None, recheck=True)
    if (
        any(result[k] != row[k] for k in ("key", "base", "old", "new", "ply"))
        or result["suffix"][:4] != row["suffix"][:4]
    ):
        raise ValueError("changed before the release check")
    if other:
        result["signal"] = row["signal"]
    if "extension" not in result:
        if result != row:
            raise ValueError("unexplained change")
    else:
        offset = result["extension"] - row["ply"]
        if (
            offset < 4
            or result["suffix"][:offset] != row["suffix"][:offset]
            or result["suffix"][offset] == row["suffix"][offset]
        ):
            raise ValueError("bad release check divergence")
    return result


def report(rows, controls, split):
    width = 4 if split == "rival" else 8
    if [r["key"] for r in rows] != [r["key"] for r in controls]:
        raise ValueError("incomplete pairs")
    trial.report(rows)
    print(
        "changed releases",
        sum("extension" in r for r in rows),
        "renewals",
        sum(r.get("renewals", 0) for r in rows),
    )
    for label, baseline in (
        ("180", [r["base"] for r in controls]),
        ("fixed", [r["score"] for r in controls]),
    ):
        print(label, summary([r["score"] for r in rows], baseline, width))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=(*trial.BATCHES, "rival"))
    p.add_argument("output", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    with a.control.open() as stream:
        controls = list(map(json.loads, stream))
    trial.games.write(
        a.output, a.workers, run, paired(source(a.paths, a.split), controls)
    )
    with a.output.open() as stream:
        report(list(map(json.loads, stream)), controls, a.split)
