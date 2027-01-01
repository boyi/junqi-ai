"""Run the same paired substitution check on two masked development positions."""

import argparse
import json
from functools import partial
from pathlib import Path

from junqi.envs.game import reconstruct
from junqi.search import front_cover
from scripts import reexposure_games as games
from scripts.riposte_stress import stress


def run(item, *, model):
    name, r = item
    base = games.ev.web.player
    f, h = r["first"], r["h"]
    v = reconstruct([0] * 30 + r["own"], 0, f, h)
    q = front_cover.offer(base, model, v, (32, 27))
    if not q or q.camp != (32, 36):
        raise ValueError("different decision on example")
    return dict(case=name, risk=q.risk, **stress(base, model, v, f, h, q))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    a = p.parse_args()
    head = json.loads(a.policy.read_text())["full"]
    src = Path(__file__).resolve().parents[1] / "tests" / "riposte_cases.json"
    games.write(
        a.output, 2, partial(run, model=head), json.loads(src.read_text()).items()
    )
