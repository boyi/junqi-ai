"""Same opponent, same observed opening, two private formations and both actions."""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct, rotate
from junqi.search import paired_reserve, press, tempo_cover
from scripts import reexposure_games as games
from scripts import tempo_check
from scripts.branch_audit import unchanged

CASES = ("63", "240")
COUNT = 12


def position(key):
    p = Path(__file__).resolve().parents[1] / "tests/press_cases.json"
    row = json.loads(p.read_text())[key]
    own = [0] * 30 + row["own"]
    h = row["h"]
    v = reconstruct(own, 0, row["first"], h)
    return own, v, h, tuple(row["attack"]), tuple(row["wait"])


@torch.no_grad()
def opponents(base, views):
    """Select the first 12 distinct armies reproducing the observed move unaided."""
    if len(views) != 2 or any(v.history != ((1, 18, 23, 0, 0, -1, -1),) for v in views):
        raise ValueError("expected a shared first move")
    proposals = [
        paired_reserve.sample(base.actor, base.base.nets, v, count=256, seed=17163)
        for v in views
    ]
    seen = set()
    result = []
    tried = 0
    for pair in zip(*proposals, strict=True):
        for b in pair:
            army = tuple(b[:30])
            if army in seen:
                continue
            seen.add(army)
            tried += 1
            m, _ = base.step(private_setup(b, 1), 1, 1, [])
            if m != (18, 23):
                continue
            other = private_setup(games.flip(b), 0)
            if rotate(base.step(other, 0, 0, [])[0], 1) != m:
                raise ValueError("opening changed with seat")
            result.append(army)
            if len(result) == COUNT:
                return tried, result
    raise ValueError("not enough opponents")


@torch.no_grad()
def run(job, *, risk):
    k, army, key = job
    own, v, h, m, a = position(key)
    b = list(army) + own[30:]
    if len(list(unchanged(v, b, 1, h))) != 2:
        raise ValueError("different observation")
    base = games.ev.web.player
    result = {"case": key, "index": k}
    for name, player, expected in (
        ("direct", base, m),
        ("wait", tempo_cover.Player(base, risk), a),
    ):
        line, y, *_ = games.verified(b, 1, lambda p=player: (p, base))
        if line[:1] != h or tuple(line[1][1:3]) != expected:
            raise ValueError("different live opening or decision")
        result[name] = y
        result[name + "_activity"] = press.activity(line[1 : 1 + press.DEPTH])
    return result


def report(rows):
    for key in CASES:
        subset = [r for r in rows if r["case"] == key]
        if [r["index"] for r in subset] != list(range(COUNT)):
            raise ValueError("missing pair")
        c = Counter()
        for r in subset:
            c.update(
                {
                    "direct": r["direct"],
                    "wait": r["wait"],
                    "improved": int(r["direct"] > r["wait"]),
                    "worse": int(r["direct"] < r["wait"]),
                }
            )
            for name in ("direct", "wait"):
                for what in ("chain", "contact", "later", "advance"):
                    c[name + "_" + what] += r[name + "_activity"][what]
        print(key, dict(c))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.ev.web.setup()
    tried, armies = opponents(games.ev.web.player, [position(k)[1] for k in CASES])
    print("tried", tried, flush=True)
    jobs = [(i, b, k) for i, b in enumerate(armies) for k in CASES]
    games.write(
        a.output, a.workers, partial(run, risk=tempo_check.frozen(a.policy)), jobs
    )
    with a.output.open() as f:
        report(list(map(json.loads, f)))
