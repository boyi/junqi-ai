"""Export three machine exercises without enemy deployments."""

import argparse
import json
from itertools import chain
from pathlib import Path

import torch

from junqi.envs.game import private_setup, reconstruct
from junqi.search import outlast, quiet_tempo
from scripts import outlast_study as page

NOTES = {
    ("151", 96): "营长去 B1 会被 J1 的来子吃掉。先撤到 D2，再经 D3、E4，19 手后夺旗。",
    (
        "140b",
        52,
    ): "连长走 G3 被吃，工兵随后从 J2 转去 I2，经 H4、I5 在 B2 排雷，夺下 A2。保住连长反而丢旗。",
    ("150", 158): "连长从 K1 上 D1，接着经 C2、B2 夺旗。退到 J2 则被对手抢先一步。",
}


def rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


@torch.no_grad()
def run(inputs, output):
    page.ev.web.setup()
    base = page.ev.web.player
    gate = quiet_tempo.Contact(base.base.nets, None)
    packs = {}
    for g, r in chain(
        *(
            zip(rows(a), rows(b), strict=True)
            for a, b in zip(inputs[::2], inputs[1::2], strict=True)
        )
    ):
        key = g["group"], g["game"]
        if key not in NOTES:
            continue
        b, f, h, t = g["board"], g["first"], g["events"], r["at"]
        if key != (r["group"], r["game"]) or key in packs:
            raise ValueError("unexpected fork")
        v = reconstruct(private_setup(b, 0), 0, f, h[:t])
        q = outlast.propose(base.actor, v, tuple(h[t][1:3]))
        if not q or list(q.move) != r["suffix"][0][1:3] or r["base"] != g["score"]:
            raise ValueError("wrong candidate")
        # All three are decided by the route or contact check alone.
        choice = gate(base.actor, v, q)
        a = page.arm(b, f, h, g["score"])
        z = page.arm(b, f, h[:t] + r["suffix"], r["score"])
        packs[key] = {
            "at": t,
            "own": private_setup(b, 0)[30:],
            "games": [a, z, z if choice else a],
        }
    names = [
        (n, 0, f"{g} 第 {i} 局", note, "同一局面只比较两手。")
        for n, ((g, i), note) in enumerate(NOTES.items(), 1)
    ]
    html = page.render(
        [packs[k] for k in NOTES],
        studies=names,
        title="救子还是抢旗？",
        number=151,
        labels=("140 原着", "保子", "实验选择"),
        footer="机器对局，第三栏标出补充方案在固定抽样下选中的路线。换一批暗阵可能改变选择。",
    )
    with output.open("x") as f:
        f.write(page.exercise(html, defence=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs=4, type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
