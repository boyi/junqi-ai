"""Did an apparently safer move block one attack by inviting another?"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.search import advance140, interpose, paired_reserve, regroup
from scripts import cost_stress
from scripts import reexposure_games as games
from scripts import reexposure_match as match
from scripts.branch_audit import unchanged


def position():
    src = Path(__file__).resolve().parents[1] / "tests/redeploy_cases.json"
    x = json.loads(src.read_text())["11"]
    t = x["t"]
    own, f, h = [0] * 30 + x["own"], x["first"], x["events"]
    v = reconstruct(own, 0, f, h)
    w = regroup.Watch(
        reconstruct(own, 0, f, h[:t]), tuple(x["attack"]), tuple(h[t][1:3])
    )
    return v, w, tuple(x["repeat"]), f, h


@torch.no_grad()
def run(job):
    b, risk = job
    base = games.ev.web.player
    v, w, m, f, h = position()
    args = list(unchanged(v, b, f, h))
    pending = regroup.State(decided=True, watch=w)
    done = regroup.State(decided=True)
    a = (41, 40)
    match.verify_choice(base, args, None, (m, advance140.State()))
    match.verify_choice(regroup.Player(base, risk, "develop"), args, pending, (a, done))
    match.verify_choice(
        interpose.Careful(base, risk, "develop"), args, pending, (m, done)
    )
    line, y = cost_stress.play(base, b, f, h, m)
    alt, z = cost_stress.play(base, b, f, h, a)
    e = alt[1] if len(alt) > 1 else None
    hit = e and e[1:3] == [5, 40]
    return {
        "direct": y,
        "wait": z,
        "win": int(y > z),
        "loss": int(y < z),
        "taken": int(bool(hit and e[3] == 1)),
        "trade": int(bool(hit and e[3] == 3)),
        "another": int(len(line) > 1 and line[1][1:3] == [5, 45]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.ev.web.setup()
    base = games.ev.web.player
    with torch.no_grad():
        boards = paired_reserve.sample(
            base.actor, base.base.nets, position()[0], count=12, seed=16911
        )
    if len(boards) != 12:
        raise ValueError("missing armies")
    risk = json.loads(a.policy.read_text())["full"]
    games.write(a.output, a.workers, run, [(b, risk) for b in boards])
    counts = Counter()
    with a.output.open() as f:
        for x in map(json.loads, f):
            counts.update(x)
    print(dict(counts))
