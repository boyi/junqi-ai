"""Compute candidate inputs without reading any continuation labels."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import reconstruct
from junqi.models.policy import load_actor
from junqi.search.after_score import draw, options
from junqi.training.branches import decision
from junqi.training.storage import records
from scripts.after_rows import grouped
from scripts.check_draws import choose


def prepare(actor, v, old, new):
    if old != choose(actor, v) or new not in options(v, old):
        raise ValueError("inconsistent candidate")
    return draw(actor, v, [old, new])


def run(base, sources, forks, extra, output):
    torch.set_num_threads(1)
    actor = load_actor(base)
    rows = dict(grouped(sources))
    keys, features, teachers = [], [], []
    for x in records(forks):
        r = rows[x["n"]]["pair"][x["f"]]
        v = decision(r, x["t"])
        if r["events"][x["t"]][0] != x["side"]:
            raise ValueError("wrong acting player")
        features.append(prepare(actor, v, tuple(x["old"]), tuple(x["new"])))
        keys.append(x)
        if len(keys) % 32 == 0:
            print(len(keys), flush=True)
    for prefix, teacher in extra:
        v = reconstruct(**json.loads(Path(prefix).read_text()))
        a, b = json.loads(Path(teacher).read_text())["moves"]
        teachers.append([a, b])
        features.append(prepare(actor, v, tuple(a), tuple(b)))
    with output.open("xb") as f:
        torch.save(
            {"keys": keys, "teachers": teachers, "features": torch.stack(features)}, f
        )
    print(len(keys), len(extra), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "forks", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--extra", nargs=2, action="append", default=[])
    run(**vars(p.parse_args()))
