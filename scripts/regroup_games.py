"""Run both decisions on-policy to the terminal. Never share a referee with the policy."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.agents.inference import neural_prior
from junqi.envs.game import replay
from junqi.models.regroup import WIDTH, features, offer, repeat
from scripts import reserve_arena as arena


def play(group, seat, *, prefix=()):
    decisions = {}

    def propose(k, v, choice, notice):
        old = v.actions[choice]
        if k in decisions or not repeat(v, old):
            return choice
        p = neural_prior(arena.player.actor, v)
        alternative = offer(v, old, p)
        if alternative is None:
            return choice
        alt, guard = alternative
        x = features(v, p, old, alt, guard)
        if any(len(row) != WIDTH for row in x):
            raise ValueError("wrong width")
        decisions[k] = {"x": x, "t": len(v.history), "moves": [old, v.actions[alt]]}
        decisions[k]["staged"] = bool(
            notice and notice[0] == len(v.history) - 2 and notice[1] > 0
        )
        return alt if k % 2 else choice

    rows = arena.play(
        group, seat, ("unseen", "unseen"), prefix=prefix, intervene=propose
    )
    result = []
    for k in range(0, len(rows), 2):
        a, b = rows[k][0], rows[k + 1][0]
        d = decisions.get(k)
        if d != decisions.get(k + 1):
            raise ValueError("unstable offer")
        if d is None:
            if a["events"] != b["events"]:
                raise ValueError("unscreened divergence")
        else:
            t = d["t"]
            if a["events"][:t] != b["events"][:t] or a["events"][t] == b["events"][t]:
                raise ValueError("bad fork")
        result.append((a, b, d))
    return result


def batch(group):
    rows = [{"n": n, "families": f, "board": b, "cases": []} for n, f, b in group]
    for i, (a, b, d) in enumerate(play(group, 0)):
        replay(a)
        replay(b)
        if d:
            d.pop("staged")
            d.update(first=a["first"], scores=[arena.points(a), arena.points(b)])
            rows[i // 2]["cases"].append(d)
    return rows


def run(output, split, count, seed, workers):
    total = 0
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=arena.setup) as pool,
    ):
        for k, group in enumerate(pool.map(batch, arena.blocks(split, count, seed)), 1):
            for row in group:
                total += len(row["cases"])
                print(json.dumps(row, separators=(",", ":")), file=out)
            if k == 1 or k % 8 == 0:
                out.flush()
                print(k * 32, total, flush=True)
    print(count, total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=("train", "dev"))
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
