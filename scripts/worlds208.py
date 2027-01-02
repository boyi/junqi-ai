"""Stress-test two development forks on compatible armies. No original rival stored."""

import argparse
import json
from pathlib import Path

from junqi.models.flag_signal import draws
from junqi.search import sample208 as policy
from junqi.search.evidence import Evidence
from scripts.branch_audit import unchanged
from scripts.fresh198 import games, player
from scripts.last192 import ending
from scripts.save_worlds import Prefix

CASES = Path(__file__).resolve().parents[1] / "tests/sample208.json"


def example(row):
    h, f = row["events"], row["first"]
    old = tuple(row["old"])
    v = policy.reconstruct([0] * 30 + row["own"], 0, f, h)
    return v, old, f, h


def jobs(count):
    if count < 1:
        raise ValueError("empty sample")
    for row in json.loads(CASES.read_text())[1:]:
        v, old, f, h = example(row)
        live = tuple(Evidence(v.history).at.values())
        seen = set()
        for b in draws(v, count * 12, 208000 + len(h)):
            profile = tuple(b[i] for i in live)
            if profile in seen:
                continue
            seen.add(profile)
            if len(list(unchanged(v, b, f, h))) != 2:
                raise ValueError("missing view")
            yield len(seen), b, f, h, old, tuple(row["safe"][0])
            if len(seen) == count:
                break
        if len(seen) != count:
            raise ValueError("insufficient distinct live assignments")


def run(job):
    index, b, f, h, old, new = job
    k = len(h)
    result = {"ply": k + 1, "draw": index}
    for name, expected in (("ref", old), ("five", new)):

        def make(name=name):
            agent = player() if name == "ref" else policy.Player(player())
            return Prefix(agent, h, 0), Prefix(player(), h, 1)

        line, y, *_ = games.verified(b, f, make)
        if line[:k] != h or tuple(line[k][1:3]) != expected:
            raise ValueError("different choice on identical prefix")
        result[name] = {"score": y, "end": ending(b, f, line), "tail": line[k:]}
    print(
        k + 1,
        index,
        result["five"]["tail"][0][3],
        result["ref"]["score"],
        result["five"]["score"],
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    games.write(a.path, a.workers, run, list(jobs(a.count)))
