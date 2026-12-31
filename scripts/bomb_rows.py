"""Derive public panels and attach independent paired terminal rewards."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.models import reply_graph
from junqi.models.bomb_value import panel
from junqi.search.bomb_choice import offer
from junqi.search.evidence import Evidence
from junqi.training.storage import append, records
from scripts import siege_trial as agent
from scripts.after_rows import grouped
from scripts.contact_trial import reference
from scripts.search_labels import replay_line


def locate(row, ref):
    f, p, t = ref["key"]
    if f not in (0, 1) or p not in (0, 1) or t < 0:
        raise ValueError("invalid seat or step")
    r = row["pair"][f]
    events, pts, _ = reference(r, p, None, None)
    b = [-k for k in r["initial"][::-1]] if p else r["initial"]
    v = reconstruct(private_setup(b, 0), 0, f ^ p, events[:t])
    old = tuple(events[t][1:3])
    if events[t][0] or old != tuple(ref["old"]) or ref["points"] != pts:
        raise ValueError("wrong reference")
    pair = offer(agent.actor, v, old)
    if not pair or pair != tuple(map(tuple, ref["pair"])):
        raise ValueError("different pair")
    return v, old, pair, b, {"events": events[t:], "score": pts}


def row_features(row, ref, response=None):
    n = ref["group"]
    if "key" not in ref:
        if ref != {"group": n}:
            raise ValueError("unexpected empty row")
        return ref
    v, old, pair, b, base = locate(row, ref)
    x = panel(agent.actor, v, pair, old, response)
    if x is None:
        raise ValueError("missing hypotheses")
    # Both lines and the actual target are labels. Neither enters panel().
    lines = [base, ref["line"]] if pair.bomb == old else [ref["line"], base]
    for move, line in zip(pair, lines, strict=True):
        replay_line(b, v, move, line)
    cell = pair.bomb[1]
    rank = -b[Evidence(v.history).at[cell]]
    if rank not in x.ranks:
        raise ValueError("impossible label")
    return {
        "group": n,
        "panel": x,
        "old_bomb": pair.bomb == old,
        "rank": rank,
        "scores": [l["score"] for l in lines],
    }


def run(base, sources, pairs, output, response):
    model = reply_graph.load(response) if response else None
    agent.setup(base)
    output.touch(exist_ok=False)
    for (n, row), ref in zip(grouped(sources), records(pairs), strict=True):
        if ref["group"] != n:
            raise ValueError("wrong group")
        append(output, [row_features(row, ref, model)])
        if (n + 1) % 64 == 0:
            print(n + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("pairs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--response", type=Path)
    run(**vars(p.parse_args()))
