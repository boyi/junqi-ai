"""Test reserve duration from the opening. Treat both initiatives as a cluster."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from junqi._engine import Batch

from junqi.agents.reserve import Player, State
from junqi.envs.game import Memory, private_setup, replay, rotate
from junqi.models.policy import encode
from junqi.training.games import Table
from scripts.assault_arena import fingerprint, losses
from scripts.assault_games import blocks
from scripts.formation_arena import points
from scripts.formation_eval import opening_losses, verify

MODES = (0, "still", "learned")


def setup():
    global player
    torch.set_num_threads(1)
    player = Player()


def resolve_ties(actor, views, logits):
    """Break batch-dependent near ties by evaluating the individual observation."""
    if logits.shape[1] < 2:
        return
    top = logits.topk(2, dim=1).values
    for k in ((top[:, 0] - top[:, 1]) <= 1e-4).nonzero().flatten().tolist():
        v = views[k]
        logits[k, : len(v.actions)] = actor(encode([v], informed=True))[0]


@torch.no_grad()
def play(
    group, seat, modes=MODES, *, gates=True, prefix=(), intervene=None, initiative=None
):
    """In stress tests replay only the opponent moves. Verify our entire prefix."""
    if initiative is not None and (prefix or initiative not in (0, 1)):
        raise ValueError("need a single opening initiative without a prefix")
    order = (
        (prefix[0][0],) if prefix else ((0, 1) if initiative is None else (initiative,))
    )
    tables = []
    for _, _, b in group:
        for first in order:
            for _ in modes:
                board = [-r for r in b[::-1]] if seat else b.copy()
                roles = ("061", "candidate") if seat else ("candidate", "061")
                tables.append(Table(len(tables), board, first ^ seat, roles))
    env = Batch([(t.initial, t.first) for t in tables])
    memories = [
        [Memory(private_setup(t.initial, k), k, t.first) for k in (0, 1)]
        for t in tables
    ]
    states = [State() for _ in tables]
    offers = [[] for _ in tables]
    active = list(range(len(tables)))
    while active:
        turns = [r[0] for r in env.decisions(active)]
        views = [memories[k][p].decision() for k, p in zip(active, turns, strict=True)]
        logits = player.actor(encode(views, informed=True))
        if intervene is not None:
            resolve_ties(player.actor, views, logits)
        picked = []
        for ix, (k, p, v, top) in enumerate(
            zip(active, turns, views, logits.argmax(1).tolist(), strict=True)
        ):
            choice = top
            if p == seat:
                prev = states[k]
                mode = modes[k % len(modes)]
                choice, states[k] = player.pick(
                    v, logits[ix, : len(v.actions)], mode, prev, gates=gates
                )
                if states[k].until != prev.until:
                    t = len(v.history)
                    offers[k] = [t, (states[k].until - t) // 2]
                if intervene is not None:
                    choice = intervene(k, v, choice, tuple(offers[k]))
            move = rotate(v.actions[choice], p)
            if p != seat and len(v.history) < len(prefix):
                move = rotate(prefix[len(v.history)][1:3], seat)
            picked.append((k, move))
        for k, (event, result) in zip(active, env.step(picked), strict=True):
            t = tables[k]
            t.events.append(event)
            t.result = result
            for mem in memories[k]:
                mem.push(event)
        active = [k for k in active if tables[k].result is None]
    if prefix:
        from junqi.challenge119 import reverse

        expected = [reverse(e) if seat else tuple(e) for e in prefix]
        for table in tables:
            if list(map(tuple, table.events[: len(prefix)])) != expected:
                raise ValueError("changed public prefix")
    return [(t.record(), o) for t, o in zip(tables, offers, strict=True)]


def batch(group, *, modes=MODES):
    out = []
    a, b = play(group, 0, modes), play(group, 1, modes)
    for k, ((r, offer), (s, other)) in enumerate(zip(a, b, strict=True)):
        verify(r, s)
        replay(r)
        if offer != other:
            raise ValueError("rotation changed option")
        n, fam, board = group[k // (2 * len(modes))]
        if k % len(modes) == 0:
            row = {
                "n": n,
                "families": fam,
                "setup": fingerprint(board),
                "first": r["first"],
                "outcomes": [],
            }
            out.append(row)
        elif row["outcomes"][0]["offer"][:1] != offer[:1]:
            raise ValueError("different first offer")
        engineers, low, attack = opening_losses(board, r["events"])
        row["outcomes"].append(
            {
                "score": points(r),
                "offer": offer,
                "engineers": engineers,
                "low": low,
                "attack": attack,
                "mines": losses(r),
            }
        )
    return out


def ci(diff, rng):
    pairs = diff.reshape(-1, 2).mean(1)
    draws = np.concatenate(
        [rng.choice(pairs, (100, len(pairs))).mean(1) for _ in range(100)]
    )
    return np.quantile(draws, [0.025, 0.975]).round(5)


def summary(rows, modes=MODES):
    if not rows or len(rows) % 2:
        raise ValueError("unpaired results")
    for n, (a, b) in enumerate(zip(rows[::2], rows[1::2], strict=True)):
        if (a["n"], b["n"], a["first"], b["first"]) != (n, n, 0, 1) or a["setup"] != b[
            "setup"
        ]:
            raise ValueError("missing initiative")
    rng = np.random.default_rng(12405)
    scores = []
    for k, mode in enumerate(modes):
        results = [r["outcomes"][k] for r in rows]
        y = np.array([r["score"] for r in results])
        print(
            mode,
            [int((y == s).sum()) for s in (1, 0.5, 0)],
            float(y.mean()),
            [
                sum(r[name] for r in results)
                for name in ("engineers", "low", "attack", "mines")
            ],
            [sum(r["offer"][1:] == [h] for r in results) for h in (0, 1, 4)],
        )
        for name, ref in zip(modes[:k], scores, strict=True):
            d = y - ref
            print(
                "vs",
                name,
                int((d > 0).sum()),
                int((d < 0).sum()),
                float(d.mean()),
                ci(d, rng),
                flush=True,
            )
        scores.append(y)


def run(output, split, count, seed, workers, guarded):
    modes = (0, "learned", "unseen") if guarded else MODES
    rows = []
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup) as pool,
    ):
        for group in pool.map(partial(batch, modes=modes), blocks(split, count, seed)):
            rows.extend(group)
            for row in group:
                print(json.dumps(row), file=out)
            out.flush()
            if len(rows) % 512 == 0 or len(rows) == 64:
                print(len(rows), flush=True)
    summary(rows, modes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--guarded", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    run(**vars(p.parse_args()))
