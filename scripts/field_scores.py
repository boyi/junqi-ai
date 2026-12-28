"""Paired Brier losses at the first mine approach, before either move is chosen."""

import argparse
import json
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup, replay
from junqi.models.policy import load_actor
from junqi.search.evidence import Evidence
from junqi.search.guard import Guard
from junqi.search.minefield import blend, relevant, targets
from junqi.training.storage import records


def first(search, mem, events):
    for t, event in enumerate(events):
        if mem.turn == mem.side:
            v = mem.decision()
            if any(
                j < 10 and v.board[j] == -13 and not v.moved[j] for _, j in v.actions
            ):
                ev = Evidence(v.history)
                guard = Guard(v, ev)
                if relevant(v, guard):
                    raw = search.distribution(ev, v.history).tolist()
                    pred = blend(ev, raw, search.field, search.share)
                    return t + 1, [
                        (j, raw[j][10], pred[j][10]) for j in sorted(targets(v, guard))
                    ]
        mem.push(event)
    return None


def score(search, folder):
    rows = []
    for path in sorted(folder.glob("*.jsonl")):
        for rec in records(path):
            replay(rec)
            side = rec["players"].index("new")
            mem = Memory(private_setup(rec["initial"], side), side, rec["first"])
            forecast = first(search, mem, rec["events"])
            if forecast is None:
                continue
            ply, scores = forecast
            # All targets were selected using the masked position. A possible
            # mine cannot have moved, so score against the corresponding origin.
            for j, net, p in scores:
                cell = 59 - j if side else j
                rows.append(
                    {
                        "file": path.name,
                        "game": rec["game"],
                        "ply": ply,
                        "cell": j,
                        "net": net,
                        "p": p,
                        "mine": abs(rec["initial"][cell]) == 11,
                    }
                )
    if not rows:
        raise ValueError("no mine approaches")
    return {
        "folder": folder.name,
        "rows": rows,
        "brier": {
            k: sum((r[k] - r["mine"]) ** 2 for r in rows) / len(rows)
            for k in ("net", "p")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    search = load_actor(args.model).search
    for folder in args.folders:
        print(json.dumps(score(search, folder)), flush=True)
