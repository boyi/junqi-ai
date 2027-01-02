"""Diagnostic only. Repeat selected decision points on new compatible live ranks."""

import argparse
import json
from pathlib import Path

from junqi.models.flag_signal import draws
from junqi.search.evidence import Evidence
from scripts import duel209
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix
from scripts.worlds208 import example

CASES = Path(__file__).resolve().parents[1] / "tests/delta209.json"


def jobs(model, cases=CASES):
    for row in json.loads(cases.read_text()):
        v, old, f, h = example(row)
        new = tuple(row["new"])
        live = tuple(Evidence(v.history).at.values())
        profiles = set()
        for b in draws(v, 64, 209000 + len(h)):
            profile = tuple(b[i] for i in live)
            if profile in profiles:
                continue
            if len(list(unchanged(v, b, f, h))) != 2:
                raise ValueError("different public events")
            profiles.add(profile)
            yield len(profiles), b, f, h, old, new, model
            if len(profiles) == 8:
                break
        if len(profiles) != 8:
            raise ValueError("insufficient live variation")


def run(job):
    index, b, f, h, old, new, model = job
    k = len(h)
    result = {"draw": index, "ply": k + 1}
    for name, m in (("base", old), ("net", new)):

        def make(name=name):
            agent = (
                player()
                if name == "base"
                else duel209.policy.Player(
                    player(), duel209.weights(model), confirm=False
                )
            )
            return Prefix(agent, h, 0), Prefix(player(), h, 1)

        line, y, left, right = games.verified(b, f, make)
        if line[:k] != h or tuple(line[k][1:3]) != m:
            raise ValueError("different choice on identical prefix")
        if name == "net" and (
            left[0].player.change != right[0].player.change
            or left[0].player.change[:2] != (k, old)
        ):
            raise ValueError("different intervention")
        result[name] = {"score": y, "end": ending(b, f, line), "tail": line[k:]}
    print(k + 1, index, result["base"]["score"], result["net"]["score"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--slips", action="store_true", help="post hoc loss examples")
    a = parser.parse_args()
    cases = CASES.with_name("slips209.json") if a.slips else CASES
    games.write(a.out, a.workers, run, list(jobs(a.model, cases)))
