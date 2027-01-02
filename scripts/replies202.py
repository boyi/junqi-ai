"""Post-hoc referee audit. How often did a possible counterattack get played?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from junqi._engine import Game

from junqi.models.battle202 import CLASSES, load
from junqi.search.officer_contact import accept
from scripts.labels202 import label
from scripts.report202 import observations, offer


def reply(b, f, h, k):
    g = Game(b, f)
    for e in h[:k]:
        if g.step(tuple(e[1:3])) != e:
            raise ValueError("bad prefix")
    if h[k][0] != 0:
        raise ValueError("wrong seat")
    attack = tuple(h[k][1:3])
    outcome = label(g.get_global_state()[0], attack)
    if g.step(attack) != h[k]:
        raise ValueError("bad contact")
    if outcome != 1:
        return CLASSES[outcome]
    counter = h[k + 1]
    if g.step(tuple(counter[1:3])) != counter:
        raise ValueError("bad reply")
    if counter[2] == attack[1] and counter[3] in (1, 3):
        return "exposed-taken"
    return "exposed-other"


def report(control, forks, model):
    counts = Counter()
    for key, b, f, h, y, _, r in observations(control, forks):
        if not r:
            continue
        option = offer(b, f, h, r)
        old, new = accept(option), accept(option, model)
        # Only after the policies commit, use the complete reference board.
        category = reply(b, f, h, r["ply"] - 1)
        if old != new:
            print("changed", key, r["ply"], category, old, new, y, r["score"])
        for name, used in (("always", True), ("baseline", old), ("learned", new)):
            if used:
                counts[name, category, "n"] += 1
                counts[name, category, "delta"] += r["score"] - y
    for key in sorted(counts):
        if key[-1] == "n":
            print(*key[:2], counts[key], counts[key[0], key[1], "delta"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("control", type=Path)
    p.add_argument("forks", type=Path)
    p.add_argument("--weights", type=Path, default=Path("configs/battle202.json"))
    a = p.parse_args()
    torch.set_num_threads(1)
    report(a.control, a.forks, load(json.loads(a.weights.read_text())))
