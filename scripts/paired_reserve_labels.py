"""Independent terminal labels for the two public moves, including a third defence."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import paired_reserve as policy
from scripts import outlast_extend as extend

ev = extend.ev


def labels(job):
    g, p, x = job
    r = {"group": g["group"], "game": g["game"], "base": g["score"]}
    b, f, h = g["board"], g["first"], g["events"]
    if (
        any(r[k] != m[k] for k in r for m in (x, p))
        or x.get("at") != p.get("at")
        or ev.arena.result(b, f, h) != g["score"]
    ):
        raise ValueError("misaligned control")
    if "at" not in p:
        if "score" in p or "x" in x:
            raise ValueError("missing fork")
        return r
    t = p["at"]
    own = private_setup(b, 0)
    v = reconstruct(own, 0, f, h[:t])
    if (
        t != len(v.history)
        or p["offer"]["old"] != h[t][1:3]
        or h[t][0] != 0
        or h[t][3] != 0
    ):
        raise ValueError("invalid branch point")
    before = ev.mobility(own, f, h, t)
    ref = policy.result(v, h[t:], g["score"], any(k < 2 for k in before))
    if (
        ref.depleted != x["depleted"]
        or ref.taken != x["taken"]
        or before != p["before"]
        or x["score"] != p["score"]
        or ev.arena.result(b, f, h[:t] + p["suffix"]) != p["score"]
    ):
        raise ValueError("invalid archived outcome")
    original, score, changed = extend.play((g, p))
    r.update(
        at=t,
        offer=p["offer"],
        score=score,
        original=original,
        changed=changed,
        taken=ref.taken,
        depleted=ref.depleted,
        reply=ref.reply,
        risk=x["x"][0],
        short=x["x"][1],
    )
    return r


def run(source, pairs, features, output, workers):
    with (
        source.open() as a,
        pairs.open() as b,
        features.open() as c,
        output.open("x") as f,
        ProcessPoolExecutor(workers, initializer=ev.web.setup) as pool,
    ):
        jobs = zip(*(map(json.loads, k) for k in (a, b, c)), strict=True)
        for r in pool.map(labels, jobs):
            print(json.dumps(r, separators=(",", ":")), file=f, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("source", "pairs", "features", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    run(**vars(parser.parse_args()))
