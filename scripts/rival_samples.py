"""Compare the 146 attacks against matched posterior simulations and network forecasts."""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search.rival_draws import DRAWS, responses
from scripts import rival_camp as camp

ev = camp.ev


def sample(job):
    g, i, b, f, h, old, new, paths = job
    v = reconstruct(private_setup(b, 0), 0, f, h)
    choices = [tuple(line[0][1:3]) for line in (old, new)]
    strikes = {(h[-1][2], j) for j, _ in paths}
    checks = [Counter(), Counter()]
    for both in responses(ev.web.player.actor, v, choices, verify=True):
        for votes, reply in zip(checks, both, strict=True):
            if reply:
                votes[reply[:2]] += 1
    return [
        (
            g,
            i,
            sum(c[a] for a in strikes) / DRAWS,
            min(c, key=lambda k: (-c[k], k)) if c else None,
        )
        for c in checks
    ]


def run(source, report, actual, output, fast, workers):
    jobs = camp.cases(camp.trial.sample(source, fast), report)
    ev.web.setup()
    rows = [[], []]
    with (
        actual.open() as inp,
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        for pair in pool.map(sample, jobs):
            for j, (g, i, p, guess) in enumerate(pair):
                r = json.loads(next(inp))
                if (r["group"], r["game"], r["camp"]) != (g, i, j):
                    raise ValueError("unaligned forecasts")
                r.update(draws=p, guess=guess)
                print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
                rows[j].append(r)
        if inp.readline():
            raise ValueError("incomplete comparisons")
    for j, group in enumerate(rows):
        print(
            j,
            len(group),
            sum(r["draws"] for r in group) / len(group),
            sum((r["strike"] - r["draws"]) ** 2 for r in group) / len(group),
            sum(r["guess"] == tuple(r["search"]) for r in group),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("source", "report", "actual", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--fast", nargs=2)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
