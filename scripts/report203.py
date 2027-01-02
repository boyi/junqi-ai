"""Check the branch, then compare delay rules without reading either future."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import engineer_delay
from junqi.search.officer_contact import Option
from junqi.search.retaliate203 import THRESHOLD, Player
from scripts import report202, score203
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.replies202 import reply


def check_option(actor, b, f, h, r):
    k = r["ply"] - 1
    raw = r["option"]
    original, other = tuple(raw["attack"]), tuple(raw["quiet"])
    if not 30 <= k < len(h) or h[k][:3] != [0, *original]:
        raise ValueError("wrong position")
    v = reconstruct(private_setup(b, 0), 0, f, h[:k])
    option = Option(original, other, tuple(raw["features"]))
    if original not in v.actions or Player.propose(actor, v, original) != option:
        raise ValueError("not the public proposal")
    return option


def decisions(option, net):
    small, model = net
    constant, risk = model.probabilities(option.features)
    contact = small.probabilities(option.features)[1]
    rules = {
        "always": True,
        "constant": constant >= THRESHOLD,
        "contact": contact >= THRESHOLD,
        "context": model.delay(option),
    }
    return rules, (constant, contact, risk)


def results(path, net):
    actor = player().actor
    for n, b, f, r in score203.controls(path):
        if len(r["offers"]) != 2:
            raise ValueError("missing perspective")
        for s, offer in enumerate(r["offers"]):
            if offer is None:
                yield {}
                continue
            a, t, h = games.orient(b, f, r["events"], s)
            option = check_option(actor, a, t, h, offer)
            rules, prob = decisions(option, net)
            # Exploratory only. This rule was suggested by a failure in this cohort.
            v = reconstruct(private_setup(a, 0), 0, t, h[: offer["ply"] - 1])
            path_to_mine = engineer_delay.route(v, option)
            rules["guarded"] = rules["context"] and not path_to_mine
            if path_to_mine:
                print(
                    "engineer",
                    n + 1,
                    f,
                    s,
                    offer["ply"],
                    path_to_mine,
                    rules["context"],
                )
            # Only now access the realised reply, intervention and outcomes.
            report202.validate(a, t, h, offer, option.attack, option.quiet)
            k = offer["ply"] - 1
            y = 1 - r["score"] if s else r["score"]
            alt = offer["score"]
            category = reply(a, t, h, k)
            print(
                "offer",
                (n + 1, f, s),
                k + 1,
                option.attack,
                option.quiet,
                *[round(p, 4) for p in prob],
                category,
                y,
                alt,
                ending(a, t, h),
                ending(a, t, h[:k] + offer["tail"]),
            )
            yield {name: (y, alt, category) for name, ok in rules.items() if ok}


def report(rows):
    diff = {}
    for name in ("always", "constant", "contact", "context", "guarded"):
        delta = []
        counts = Counter()
        totals = Counter()
        for row in rows:
            z = 0.0
            if name in row:
                y, a, category = row[name]
                z = a - y
                counts[category] += 1
                totals[category] += z
            delta.append(z)
        d = diff[name] = np.array(delta)
        print(
            name,
            sum(counts.values()),
            "up/same/down",
            int((d > 0).sum()),
            int(sum(counts.values()) - (d != 0).sum()),
            int((d < 0).sum()),
            "sum",
            d.sum(),
            "rate",
            d.mean(),
            report202.interval(d),
        )
        print(counts, totals)
    for base in ("always", "constant", "contact"):
        d = diff["context"] - diff[base]
        changed = sum(("context" in row) != (base in row) for row in rows)
        print("context minus", base, changed, d.sum(), d.mean(), report202.interval(d))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("--weights", type=Path, default=Path("configs/reply203.json"))
    a = p.parse_args()
    torch.set_num_threads(1)
    report(list(results(a.control, score203.models(a.weights))))
