"""Diagnostic of the rollout policy after one forced intervention. No live policy hooks."""

from itertools import islice
from pathlib import Path

import torch

from junqi.envs.game import rotate
from junqi.models.policy import encode
from junqi.search.tree import Simulation
from junqi.training.storage import records
from scripts.intent_rows import contexts
from scripts.search_labels import replay_line

LENGTHS = (0, 1, 2, 4, 8, 16, 32)


def lines(folder: Path, split):
    sources = {}
    labels = (x for x in records(folder / (split + ".jsonl")) if not x["blocked"])
    for job, z in zip(contexts(folder, split), labels, strict=True):
        key, v, old, m, j = job
        if key != z["key"] or m != tuple(z["move"]) or j != z["target"]:
            raise ValueError("unaligned source")
        name, i, f, t = key
        p = z["side"]
        if name not in sources:
            sources[name] = list(records(folder / (name + ".jsonl")))
        r = sources[name][i]["pair"][f]
        if p != r["events"][t][0]:
            raise ValueError("wrong side")
        b = r["initial"]
        if p:
            b = [-r for r in b[::-1]]
        events = [
            [
                q ^ p,
                *rotate((x, y), p),
                o,
                *([59 - k if k >= 0 else -1 for k in (c, a)] if p else [a, c]),
            ]
            for q, x, y, o, a, c in r["events"][t:]
        ]
        pair = ({"events": events, "score": z["base"]}, z["line"])
        for h, label in zip((old, m), pair, strict=True):
            replay_line(b, v, h, label)
        yield key, v, b, pair


def decisions(item):
    key, v, board, pair = item
    for branch, line in enumerate(pair):
        sim = Simulation(board, v.history)
        for n, e in enumerate(line["events"]):
            m = rotate(e[1:3], e[0])
            if n:
                u = sim.decision()
                if any(r < 0 and r not in (-12, -13) for r in u.board):
                    raise ValueError("opposing rank in observation")
                yield (tuple(key), branch, n), u, u.actions.index(m)
            sim.move(m)
            if sim.prefix[-1] != tuple(e):
                raise ValueError("unreproducible prefix")


def batch(observations):
    """Masks are determined from each player's own view before reading the target."""
    data = encode(observations, informed=True)
    width = data.mask.shape[1]
    legal = (
        torch.arange(width)[None, :]
        < torch.tensor([len(u.actions) for u in observations])[:, None]
    )
    return data, legal


def chunked(items, size):
    source = iter(items)
    while rows := list(islice(source, size)):
        yield rows


def prefix(item, branch, depth):
    _, v, b, pair = item
    sim = Simulation(b, v.history)
    for e in pair[branch]["events"][: 1 + depth]:
        sim.move(rotate(e[1:3], e[0]))
    return sim


@torch.no_grad()
def finish(actor, sims, *, legal=False):
    live = [s for s in sims if not s.game.is_terminal()]
    while live:
        views = [s.decision() for s in live]
        data, masks = batch(views)
        if legal:
            data = data._replace(mask=masks)
        indices = actor(data).argmax(1).tolist()
        for s, u, k in zip(live, views, indices, strict=True):
            s.move(u.actions[k])
        live = [s for s in live if not s.game.is_terminal()]
    return [(1 + s.game.get_rewards()[0]) / 2 for s in sims]
