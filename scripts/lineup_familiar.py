"""Transfer to a second pair of fast policies, with or without remembered deployments."""

import argparse
import json
from pathlib import Path

from scripts import formation_arena as arena
from scripts import formation_eval as evaluation
from scripts import lineup_audit as audit
from scripts import lineup_balance as balance
from scripts import lineup_fit as fit
from scripts.replan_eval import summary

N = 512
SEED = 17704


def run(model, adjusted):
    known = audit.samples(model, adjusted, 17701, 512, "train")
    armies = audit.samples(model, adjusted, SEED, N, "dev")
    rng = arena.stream(SEED, "rival")
    seen = {arena.identity(h) for group in armies.values() for h in group}
    rivals = [
        arena.sample(rng, [evaluation.RIVALS[i % 4]], "dev", 1, seen)[0]
        for i in range(N)
    ]
    boards = {name: evaluation.boards(own, rivals) for name, own in armies.items()}
    arena.setup(Path("junqi/web/tactic061.pt"), known)
    results = {name: {"plain": [], "aware": []} for name in audit.METHODS}
    for offset in range(0, N, 32):
        for name in audit.METHODS:
            _, scores, _ = evaluation.fast_block(
                (name, boards[name][offset : offset + 32])
            )
            for dest, y in zip(results[name].values(), scores, strict=True):
                dest.extend(y)
        print(offset + 32, flush=True)
    return results


def report(results):
    for mode in ("plain", "aware"):
        for name in audit.METHODS:
            points = results[name][mode]
            if len(points) != 2 * N:
                raise ValueError("truncated pairs")
            print(mode, name, sum(points), summary(points, results["web"][mode], 2))
        print(
            mode,
            "balanced minus pick",
            summary(results["balanced"][mode], results["pick"][mode], 2),
        )
    for name in audit.METHODS:
        print(
            name,
            "effect of memory",
            summary(results[name]["aware"], results[name]["plain"], 2),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("price", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    model = fit.load(a.model)
    with a.output.open("x") as out:
        results = run(model, balance.load(model, a.price))
        json.dump(results, out)
    report(results)
