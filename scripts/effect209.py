"""Check the paired replays and group all score differences by original opening."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from junqi.search import delta209 as p
from scripts import archive204, duel209, effect208
from scripts.fresh198 import games, player
from scripts.last192 import ending

MODES = ("net", "confirmed")


def audit(job, nets):
    _, b, f, h, _ = job
    rows = []
    for k, v, m in archive204.decisions(b, f, h):
        if offer := p.propose(player().actor, nets, v, m):
            rows.append({"ply": k + 1, **asdict(offer)})
    return json.loads(json.dumps(rows))


def lines(job, r, nets=None):
    key, b, f, h, y = job
    if r["key"] != list(key) or r["base"] != y:
        raise ValueError("wrong pairing")
    if nets is not None and r["offers"] != audit(job, nets):
        raise ValueError("offer replay mismatch")
    offers = {}
    for item in r["offers"]:
        k = item["ply"] - 1
        if (
            k <= max(offers, default=-1)
            or k >= len(h)
            or h[k][0]
            or not p.MARGIN <= item["gain"] <= 1
            or not -1 <= item["check_gain"] <= 1
            or item["attack"] != bool(not h[k][3])
            or item["move"] == h[k][1:3]
        ):
            raise ValueError("invalid offer")
        offers[k] = item
    paths = {"base": h}
    for name in MODES:
        data = r[name]
        pool = {
            k: q
            for k, q in offers.items()
            if name == "net" or q["check_gain"] >= p.VERIFY
        }
        if data["screen"] != bool(pool):
            raise ValueError("wrong screen")
        if "ply" not in data:
            if data["score"] != y or "tail" in data:
                raise ValueError("missing intervention")
            paths[name] = h
            continue
        k = data["ply"] - 1
        if (
            k not in pool
            or not data["tail"]
            or any(data[t] != val for t, val in pool[k].items())
        ):
            raise ValueError("unapproved change")
        line = h[:k] + data["tail"]
        if (
            data["old"] != h[k][1:3]
            or data["move"] != line[k][1:3]
            or data["attack"] != bool(line[k][3])
            or not 0 <= data["profiles"] <= data["boards"] <= 6
            or ending(b, f, line) != data["end"]
            or games.ev.arena.result(b, f, line) != data["score"]
        ):
            raise ValueError("wrong branch evidence")
        paths[name] = line
    return paths


def rows(src, path, nets=None):
    with path.open() as stream:
        for job, r in zip(src, map(json.loads, stream), strict=True):
            yield job, r, lines(job, r, nets)


def report(src, path, nets=None):
    boards = defaultdict(dict)
    totals = Counter()
    for job, r, paths in rows(src, path, nets):
        (n, f, s), b, first, h, y = job
        if (f, s) in boards[n] or first != (f ^ s):
            raise ValueError("bad seat")
        boards[n][f, s] = [y, *[r[mode]["score"] for mode in MODES]]
        totals["offers"] += len(r["offers"])
        totals["passes"] += sum(x["check_gain"] >= p.VERIFY for x in r["offers"])
        totals["views"] += 1
        for name in MODES:
            data = r[name]
            totals[f"{name}_score_{data['score']}"] += 1
            totals[name + "_screen"] += int(data["screen"])
            if "ply" not in data:
                continue
            k = data["ply"] - 1
            line = paths[name]
            strike = line if data["attack"] else h
            totals[name + "_changes"] += 1
            totals[name + "_attacks"] += int(data["attack"])
            totals[name + "_live"] += int(data["profiles"] > 0)
            totals[name + "_profiles"] += data["profiles"]
            totals[name + "_lost_hit"] += int(strike[k][3] == 2)
            captured = (
                strike[k][3] == 1
                and len(strike) > k + 1
                and strike[k + 1][2] == strike[k][2]
                and strike[k + 1][3] in (1, 3)
            )
            totals[name + "_immediate_reply"] += int(captured)
            print(
                name,
                job[0],
                data["ply"],
                data["old"],
                data["move"],
                y,
                data["score"],
                round(data["gain"], 3),
                round(data["check_gain"], 3),
                strike[k][3],
                int(captured),
                ending(b, first, h),
                data["end"],
            )
    if len(boards) != 36:
        raise ValueError("incomplete batch")
    effects = effect208.effect(boards)
    return {
        "counts": totals,
        "net-base": effects["one-base"],
        "confirmed-base": effects["five-base"],
        "confirmed-net": effects["five-one"],
    }


if __name__ == "__main__":
    t = argparse.ArgumentParser()
    t.add_argument("source", type=Path)
    t.add_argument("result", type=Path)
    t.add_argument("--dev", action="store_true")
    t.add_argument("--verify", type=Path)
    args = t.parse_args()
    nets = duel209.weights(args.verify) if args.verify else None
    src = duel209.source(args.source, args.dev)
    print(json.dumps(report(src, args.result, nets), sort_keys=True))
