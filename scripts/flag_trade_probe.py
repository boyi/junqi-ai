"""Do two selected losses survive swapping the entire unseen army?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.search import paired_reserve, regroup
from scripts import flag_trade_fit, tempo_check
from scripts import reexposure_games as games
from scripts.branch_audit import unchanged
from scripts.redeploy_shadow import Resume


def position(key):
    path = Path(__file__).resolve().parents[1] / "tests/flag_trade_cases.json"
    x = json.loads(path.read_text())[key]
    h, f = x["h"], x["first"]
    v = reconstruct([0] * 30 + x["own"], 0, f, h)
    return v, f, h, tuple(x["attack"]), tuple(x["wait"])


@torch.no_grad()
def run(job):
    key, i, b, model = job
    base = games.ev.web.player
    v, f, h, m, a = position(key)
    if len(list(unchanged(v, b, f, h))) != 2:
        raise ValueError("missing rotation")

    def play(make, expected):
        line, y, *_ = games.verified(b, f, lambda: (Resume(make(), h), Resume(base, h)))
        t = len(h)
        if line[:t] != h or tuple(line[t][1:3]) != expected:
            raise ValueError("unexpected decision")
        return y, line[t:]

    direct, line = play(lambda: base, m)
    wait, _ = play(lambda: regroup.Player(base, model, "develop", True), a)
    trade = flag_trade_fit.revealed(line[0], line[1] if len(line) > 1 else None)
    return {
        "case": key,
        "index": i,
        "direct": direct,
        "wait": wait,
        "better": int(direct > wait),
        "worse": int(direct < wait),
        "both": int(trade == 1),
        "bomb": int(trade == 0),
    }


@torch.no_grad()
def sample(model):
    base = games.ev.web.player
    for key in ("70", "111"):
        v = position(key)[0]
        boards = paired_reserve.sample(
            base.actor, base.base.nets, v, count=12, seed=17011
        )
        if len(set(map(tuple, boards))) != 12:
            raise ValueError("missing distinct masked setups")
        for i, b in enumerate(boards):
            yield key, i, b, model


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.ev.web.setup()
    games.write(a.output, a.workers, run, list(sample(tempo_check.frozen(a.model))))
    totals = {"70": Counter(), "111": Counter()}
    with a.output.open() as f:
        for row in map(json.loads, f):
            key = row.pop("case")
            del row["index"]
            totals[key].update(row)
    print(totals)
