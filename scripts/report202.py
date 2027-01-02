"""Compare policies per player, with both initiatives and players in each block."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.models.battle202 import WIDTH, load
from junqi.search.officer_contact import Option, accept
from scripts.fresh198 import games
from scripts.last192 import ending
from scripts.metrics202 import controls


def validate(b, f, h, r, attack, quiet):
    k = r["ply"] - 1
    if not 30 <= k < len(h) or h[k][:3] != [0, *attack]:
        raise ValueError("wrong decision")
    v = reconstruct(private_setup(b, 0), 0, f, h[:k])
    if tuple(quiet) not in v.actions or quiet == attack:
        raise ValueError("incorrect alternative")
    if "tail" in r:
        if not r["tail"] or r["tail"][0][:3] != [0, *quiet]:
            raise ValueError("bad fork")
        if games.ev.arena.result(b, f, h[:k] + r["tail"]) != r["score"]:
            raise ValueError("different fork outcome")
    return v


def reversal(b, f, h, r):
    d = r["decision"]
    m, z = d["search"], d["prior"]
    v = validate(b, f, h, r, m, z)
    contact = [bool(v.board[j]) for _, j in (m, z)]
    if contact != r["contact"] or (contact[0] != contact[1]) != ("tail" in r):
        raise ValueError("inconsistent intervention")
    return (
        ("attack" if contact[1] else "decline") if contact[0] != contact[1] else "same"
    )


def offer(b, f, h, r):
    option = Option(**r["option"])
    m, z = option.attack, option.quiet
    v = validate(b, f, h, r, m, z)
    if (
        "tail" not in r
        or v.board[m[1]] != -13
        or v.board[z[1]]
        or m[0] != z[0]
        or len(option.features) != WIDTH
        or not np.isfinite(option.features).all()
        or not np.isclose(sum(option.features[:4]), 1.0)
    ):
        raise ValueError("inconsistent option")
    return option


def observations(control, forks):
    with forks.open() as src:
        for (i, b, f, a), other in zip(
            controls(control), map(json.loads, src), strict=True
        ):
            if any(other[k] != a[k] for k in ("block", "first", "score", "events")):
                raise ValueError("different 191 control")
            if len(a["choices"]) != 2 or len(other["offers"]) != 2:
                raise ValueError("missing perspective")
            for s in (0, 1):
                board, turn, h = games.orient(b, f, a["events"], s)
                y = 1 - a["score"] if s else a["score"]
                yield (
                    (i + 1, f, s),
                    board,
                    turn,
                    h,
                    y,
                    a["choices"][s],
                    other["offers"][s],
                )


def interval(delta):
    v = np.asarray(delta, dtype=float)
    if v.shape != (144,):
        raise ValueError("need 36 boards with both players and both initiatives")
    blocks = v.reshape(36, 4).mean(axis=1)
    ids = np.random.default_rng(20202).integers(36, size=(10000, 36))
    return np.quantile(blocks[ids].mean(axis=1), [0.025, 0.975])


def report(control, forks, model):
    names = ("attack", "decline", "always", "baseline", "learned")
    policy = {name: [] for name in names}
    total = Counter()
    for key, b, f, h, y, r, q in observations(control, forks):
        row = {}
        total["plies"] += len(h) if not key[2] else 0
        if r is not None:
            kind = reversal(b, f, h, r)
            total["reversals"] += 1
            if kind != "same":
                row[kind] = r["score"]
                k = r["ply"] - 1
                d = r["decision"]
                print(
                    kind,
                    key,
                    k + 1,
                    d["search"],
                    d["prior"],
                    y,
                    r["score"],
                    h[k][3],
                    r["tail"][0][3],
                )
                total["plies"] += len(r["tail"])
        if q is not None:
            choice = offer(b, f, h, q)
            row["always"] = q["score"]
            for name, forecast in (("baseline", None), ("learned", model)):
                if accept(choice, forecast):
                    row[name] = q["score"]
            k = q["ply"] - 1
            total["plies"] += len(q["tail"])
            print(
                "option",
                key,
                k + 1,
                choice.attack,
                choice.quiet,
                h[k][3],
                y,
                q["score"],
                int("baseline" in row),
                int("learned" in row),
                ending(b, f, h),
                ending(b, f, h[:k] + q["tail"]),
            )
        for name, values in policy.items():
            values.append(row.get(name, y) - y)
            if name in row:
                total[name, "before"] += y
                total[name, "after"] += row[name]
                total[name, "base", y] += 1
                total[name, "new", row[name]] += 1
                total[name, "paired", int(np.sign(row[name] - y))] += 1
    print(total)
    for name, values in policy.items():
        print(name, sum(values), np.mean(values), interval(values))
    delta = np.subtract(policy["learned"], policy["baseline"])
    print("learned vs baseline", sum(delta), np.mean(delta), interval(delta))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("forks", type=Path)
    p.add_argument("--weights", type=Path, default=Path("configs/battle202.json"))
    a = p.parse_args()
    torch.set_num_threads(1)
    model = load(json.loads(a.weights.read_text()))
    report(a.control, a.forks, model)
