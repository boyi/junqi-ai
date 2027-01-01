"""One optional intervention per game against the original searched opponent."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from junqi.envs.game import Memory, private_setup
from junqi.models import rival
from junqi.search import rival_save as guard
from scripts import rival_rows as data
from scripts import screen_eval

ev = data.ev


def setup(folder):
    global model
    ev.web.setup()
    model = rival.load(folder, "context")


def find(actor, net, own, f, h):
    mem = Memory(own, 0, f)
    for t, e in enumerate(h):
        if not e[0] and guard.candidate(mem.board, mem.quiet, e[1:3]):
            v = mem.decision()
            if q := guard.propose(actor, net, v, tuple(e[1:3])):
                return t, q
        mem.push(e)
    return None


def execute(b, f, same=False):
    player = guard.Player(ev.web.player, model, same=same)
    line, y = ev.arena.play(player, b, f, 0)
    if ev.arena.play(player, b, f, 1) != (line, y) or ev.arena.result(b, f, line) != y:
        raise ValueError("different seats")
    return line, y


@torch.no_grad()
def compare(job):
    split, r = job
    b, f, h, y = r["board"], r["first"], r["events"], r["score"]
    if ev.arena.result(b, f, h) != y:
        raise ValueError("wrong control")
    row = {"split": split, "group": r["group"], "game": r["game"], "base": y}
    hit = find(ev.web.player.actor, model, private_setup(b, 0), f, h)
    if not hit:
        return row
    t, q = hit
    line, score = execute(b, f)
    if line == h:
        row["pending"] = True
        return row
    if line[:t] != h[:t] or tuple(line[t][1:3]) != q.move:
        raise ValueError("unexpected change")
    row.update(
        at=t,
        screen=asdict(q),
        score=score,
        suffix=line[t:],
        same_piece=h[t][1] == q.move[0],
    )
    return row


def run(folder, source, output, parts, workers):
    rows = []
    with (
        output.open("x") as out,
        ProcessPoolExecutor(workers, initializer=setup, initargs=(folder,)) as pool,
    ):
        for r in pool.map(compare, data.records(source, parts)):
            print(json.dumps(r, separators=(",", ":")), file=out, flush=True)
            rows.append(r)
            if "score" in r:
                print(
                    r["group"],
                    r["game"],
                    r["at"] + 1,
                    r["same_piece"],
                    r["base"],
                    r["score"],
                    flush=True,
                )
    for split in parts:
        print(split)
        screen_eval.report([r for r in rows if r["split"] == split], 4)
    if len(parts) > 1:
        print("combined")
        screen_eval.report(rows, 4)


def arguments():
    p = argparse.ArgumentParser()
    for field in ("folder", "source", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("parts", nargs="+", choices=tuple(data.SPLITS))
    p.add_argument("--workers", type=int, default=3)
    return vars(p.parse_args())


if __name__ == "__main__":
    run(**arguments())
