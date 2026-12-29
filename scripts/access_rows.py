"""Generate strictly masked observations first. Append future labels offline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.agents.inference import neural_prior
from junqi.envs.game import Memory, private_setup, rotate
from junqi.models.policy import load_actor
from junqi.models.shield import restore
from junqi.search.access import offers, targets
from junqi.training.storage import append
from scripts.afterstate_pairs import load
from scripts.deadline_pairs import inputs


def windows(r):
    mem = [Memory(private_setup(r["initial"], p), p, r["first"]) for p in (0, 1)]
    for t, e in enumerate(r["events"][:91]):
        p = e[0]
        if not e[3]:
            v = mem[p].decision()
            old = rotate(e[1:3], p)
            cells = targets(v, old)
            if cells:
                yield t, p, v, old, cells
        for m in mem:
            m.push(e)


def planned(r):
    for t, p, v, old, cells in windows(r):
        x = offers(v, old, cells)
        if x is not None:
            yield t, p, v, old, x


def outcome(r, t, p, old, j):
    """First probe from this officer's post, by the same officer, up to 4 turns."""
    origin = 59 - j if p else j
    mine = abs(r["initial"][origin]) == 11
    d = old[1]
    for delta, event in enumerate(r["events"][t + 1 : t + 9], 1):
        a, b = rotate(event[1:3], p)
        if event[0] != p:
            if a == j or (b == d and event[3] != 2):
                break
        elif a == d:
            if b == j:
                return mine, delta // 2
            break
        elif b == j and event[3] != 2:
            break
    return mine, 0


def proposals(v, paths, prior):
    order = dict(zip(v.actions, prior, strict=True))
    return {j: max(ms, key=order.__getitem__) for j, ms in paths.items()}


def rows(actor, net, r):
    from junqi.models.access import encode

    for t, p, v, old, (_ev, g, cells, raw, safe) in planned(r):
        prior = neural_prior(actor, v)
        candidates = proposals(v, safe, prior)
        xs = encode(net, v, old, g, cells, raw, prior)
        for j in cells:
            alt = candidates.get(j)
            label, turn = outcome(r, t, p, old, j)
            yield {
                "t": t,
                "p": p,
                "j": j,
                "old": old,
                "x": xs[j],
                "alt": alt,
                "prior": prior[v.actions.index(alt)] if alt else None,
                "rank": v.board[alt[0]] if alt else None,
                "kind": "none"
                if j not in raw
                else "direct"
                if raw[j][0][1] == j
                else "quiet",
                "mine": label,
                "turn": turn,
            }


def setup(base, model):
    global a, net
    torch.set_num_threads(1)
    a = load_actor(base)
    net = restore(load(model))


def group(row):
    return {"key": row["key"], "pair": [list(rows(a, net, r)) for r in row["pair"]]}


def collect(base, model, source, output, workers):
    output.touch(exist_ok=False)
    with ProcessPoolExecutor(
        workers, initializer=setup, initargs=(base, model)
    ) as pool:
        for n, row in enumerate(pool.map(group, inputs(source)), 1):
            append(output, [row])
            if n % 32 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("base", "model", "source", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    collect(**vars(p.parse_args()))
