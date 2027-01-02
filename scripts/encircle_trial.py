"""Both roles against 140. Validate every proof even if the first move is unchanged."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import private_setup
from junqi.search import encircle, route_attack
from scripts import assignment_trial, encircle_scan, route_check, route_variants
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged
from scripts.replan_eval import summary

BATCHES = {
    "past": tuple(
        group for names in assignment_trial.SPLITS.values() for group in names
    ),
    "fresh": games.ENCIRCLE,
}


class Observed(encircle.Player):
    """Record only the state with which this player's first proof began."""

    hit = None

    def step(self, own, seat, first, h, pending=None):
        m, post = super().step(own, seat, first, h, pending)
        if self.hit is None and isinstance(post, route_attack.Proof):
            self.hit = len(h), pending, post
        return m, post


def roles(paths, split):
    for name, path in zip(BATCHES[split], paths, strict=True):
        for g in games.stream(path):
            if g["group"] != name:
                raise ValueError("wrong batch")
            for s in (0, 1):
                yield match.role(g, s)


@torch.no_grad()
def run(g):
    base = games.ev.web.player
    b, f, h = g["board"], g["first"], g["events"]
    own = private_setup(b, 0)
    row = {
        "key": [g[k] for k in ("group", "game", "side", "first")],
        "base": g["score"],
        "score": g["score"],
    }
    stats = Counter()
    hit = encircle_scan.first_plan(own, f, h, stats)
    row.update(stats)
    if not hit:
        return row
    k, proof = hit
    counts = route_check.verify(proof)
    line, y, a, other = games.verified(b, f, lambda: (Observed(base), base))
    if not a[0].hit or a[0].hit != other[0].hit:
        raise ValueError("missing proof or seat disagreement")
    before = a[0].hit[1]
    if a[0].hit != (k, before, proof) or line[:k] != h[:k]:
        raise ValueError("first intervention differs")
    new = proof.choices[()]
    if line[k][:3] != [0, *new] or y != 1 or len(line) > k + 2 * proof.depth - 1:
        raise ValueError("failed to convert")
    candidate = encircle.Player(base)
    for army in route_variants.draws(proof.root, 12, 18001):
        inputs = list(unchanged(proof.root, army, f, h[:k]))
        if len(inputs) != 2:
            raise ValueError("missing seat")
        match.verify_choice(candidate, inputs, before, (new, proof))
    return dict(
        row,
        ply=k,
        old=h[k][1:3],
        new=new,
        depth=proof.depth,
        counts=counts,
        score=y,
        suffix=line[k:],
        original_length=len(h),
    )


def report(rows):
    changes = [r for r in rows if "ply" in r]
    print(
        "roles",
        len(rows),
        "proofs",
        len(changes),
        "roots",
        sum(r.get("roots", 0) for r in rows),
    )
    print("changed first", sum(r["old"] != r["new"] for r in changes))
    print("depth", Counter(r["depth"] for r in changes))
    print("nodes", sum((Counter(r["counts"]) for r in changes), Counter()))
    print(
        "first, second",
        [
            sum(r["score"] - r["base"] for r in changes if r["key"][3] == f)
            for f in (0, 1)
        ],
    )
    print("delta", summary([r["score"] for r in rows], [r["base"] for r in rows], 8))
    for r in changes:
        if r["base"] != 1:
            print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=BATCHES)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    games.write(a.output, a.workers, run, roles(a.paths, a.split))
    with a.output.open() as data:
        report(list(map(json.loads, data)))
