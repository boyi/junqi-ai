"""Separate private inputs from referee labels at the first reachable unknown HQ."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.models import flag_cover
from junqi.models import headquarters as hq
from junqi.training.branches import finish
from scripts import flag_location_rows as data
from scripts import flag_signal, hq_model, hq_rows
from scripts.branch_audit import unchanged


def opportunity(g):
    """Read the reference move only, without the outcome at this ply."""
    mem = Memory(private_setup(g["board"], 0), 0, g["key"][3])
    for e in g["events"]:
        if any(mem.board[h] != -13 for h in hq.HQ):
            return
        if not e[0] and any(mem.board[k] > 0 for k in (0, 2, 4, 6, 8)):
            v = mem.decision()
            if any(j in hq.HQ for _, j in v.actions):
                return v, tuple(e[1:3])
        mem.push(e)


def features(actor, v, old):
    x = hq.inputs(actor.search, v)
    rings, z = flag_cover.features(v)
    signal = flag_signal.inverse(actor, v)
    offer = hq_model.compare(actor, v, old)
    return {
        "x": x,
        "rings": rings,
        "z": z,
        "signal": signal,
        "offer": offer._asdict() if offer else None,
    }


@torch.no_grad()
def extract(batch):
    actor = data.games.ev.web.player.actor
    rows, sims = [], []
    for game in batch:
        decision = opportunity(game)
        if decision is None:
            continue
        v, old = decision
        r = features(actor, v, old)
        b = game["board"]
        f = game["key"][3]
        h = game["events"][: len(v.history)]
        for army in (b, data.swap(b)):
            list(unchanged(v, army, f, h))
        r.update(
            key=game["key"],
            ply=len(h),
            flag=b.index(-12),
            old=old,
        )
        if game["key"][0] != "archive" and r["offer"]:
            r["winner"] = game["winner"]
            o = hq_model.Offer(**r["offer"])
            _, branches = hq_rows.flag_pair(v, b, o.attack, o.other)
            sims.extend(branches)
        rows.append(r)
    scores = iter(finish(actor, sims))
    for r in rows:
        if "winner" in r:
            r["scores"] = [next(scores) for _ in range(4)]
            if r["scores"][0] != 1:
                raise ValueError("failed to capture flag")
            attack = r["offer"]["attack"]
            idx = 2 * int(attack[1] != r["flag"]) + int(attack != r["old"])
            if r["scores"][idx] != (1, 0, 0.5)[r["winner"]]:
                raise ValueError("control rollout changed")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("games", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    with a.games.open() as src:
        games = list(map(json.loads, src))
    with (
        a.output.open("x") as out,
        ProcessPoolExecutor(a.workers, initializer=data.games.ev.web.setup) as pool,
    ):
        for rows in pool.map(
            extract, (games[i : i + 32] for i in range(0, len(games), 32))
        ):
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=out)
            out.flush()
