"""Rebuild the three searched regressions, with a separate compatible-army audit."""

import argparse
import json
from pathlib import Path

from junqi._engine import Game

from junqi.envs.game import private_setup, reconstruct, replay
from junqi.models.choice_belief import distribution
from junqi.search.evidence import Evidence
from junqi.search.matched import complete
from junqi.search.sampling import Sampler
from scripts import regroup_search as search
from scripts import reserve_arena as arena
from scripts.assault_study import render

STUDIES = [
    (
        1,
        0,
        "目标退进行营",
        "第 7 手，炸弹停在 E5。D5 的目标进入 E4 行营。124 第 9 手还想让炸弹走到 C5。",
        "改走 H2 的司令到 G1。第 10 手对方进入 E5 与炸弹交换，第 83 手我方军长夺旗。",
    ),
    (
        18,
        1,
        "对照 · 普通调动也会有用",
        "第 10 手，炸弹准备从 H4 到 G3。这里上一手移动炸弹没有暂缓交换。强行改用司令走 H2，终局从胜变和。",
        "只在暂缓交换后干预的版本保留原着。第 18 手再暂缓交换，第 64 手师长夺旗。",
    ),
    (
        20,
        1,
        "别把四个回合都给炸弹",
        "第 6 手炸弹走到 E5，对方从 F3 转入 E2。124 接着走 E4、D3、C2，连续四个己方回合都在移动炸弹。",
        "第 8 手改用 H2 的司令走 G3。原版第 151 手落败，换着后第 36 手师长夺旗。",
    ),
]


def check(row, line, score):
    game = Game(row["board"], row["first"])
    for e in line:
        if game.step(tuple(e[1:3])) != e:
            raise ValueError("bad event")
    if not game.is_terminal() or (game.get_rewards()[0] + 1) / 2 != score:
        raise ValueError("bad result")


def pack(row, r):
    d = r["case"]
    t = d["t"]
    if any(r[k] != row[k] for k in ("name", "n", "first", "score")):
        raise ValueError("mismatched game")
    a, b = row["events"], r["line"]
    if a[:t] != b[:t] or [a[t][1:3], b[t][1:3]] != d["moves"]:
        raise ValueError("wrong moves")
    check(row, a, r["score"])
    check(row, b, r["after"])
    lines = [{"moves": a, "score": r["score"]}, {"moves": b, "score": r["after"]}]
    lines.append(lines[int(d["staged"])])
    return {"games": lines, "at": t, "own": private_setup(row["board"], 0)[30:]}


def matched(entry, case, count):
    prefix = entry["games"][0]["moves"][: entry["at"]]
    v = reconstruct([0] * 30 + entry["own"], 0, prefix[0][0], prefix)
    ev = Evidence(v.history, stable_sampling=True)
    weights = distribution(arena.player.belief, v.history).tolist()
    boards = complete(
        v,
        Sampler(ev, [[1.0] * 12 for _ in range(25)]),
        weights,
        count=count,
        seed=12511,
    )
    if len(set(map(tuple, boards))) != count:
        raise ValueError("duplicate hidden armies")
    group = [(n, None, b) for n, b in enumerate(boards)]
    d = search.proposal(arena.player.actor, v, tuple(case["moves"][0]))
    if (
        d is None
        or d["x"] != case["x"]
        or [list(m) for m in d["moves"]] != case["moves"]
    ):
        raise ValueError("proposal drift")

    return v, prefix, group, d


def stress(entry, case, count):
    """Use 061 without search after each intervention, on the same hidden armies."""
    v, prefix, group, d = matched(entry, case, count)

    def force(k, u, choice, _notice):
        t = len(u.history)
        if t < len(prefix):
            return u.actions.index(tuple(prefix[t][1:3]))
        if t == len(prefix):
            if u != v:
                raise ValueError("observation drift")
            return u.actions.index(d["moves"][k % 2])
        return choice

    totals = [0.0, 0.0]
    runs = [
        arena.play(group, seat, (0, 0), gates=False, prefix=prefix, intervene=force)
        for seat in (0, 1)
    ]
    for i, ((a, _), (b, _)) in enumerate(zip(*runs, strict=True)):
        arena.verify(a, b)
        replay(a)
        totals[i % 2] += arena.points(a)
    return totals


def run(original, changes, pairs, output, count):
    arena.setup()
    with pairs.open() as f:
        rows = list(search.controls(original, changes))
        samples = list(map(json.loads, f))
    selected = [rows[k - 1] for k, _, *_ in STUDIES]
    if len(samples) != len(STUDIES):
        raise ValueError("expected three results")
    packs = []
    for i, (row, r) in enumerate(zip(selected, samples, strict=True)):
        entry = pack(row, r)
        if (
            entry["at"],
            [len(g["moves"]) for g in entry["games"]],
            [g["score"] for g in entry["games"]],
        ) != [
            (8, [44, 83, 83], [0, 1, 1]),
            (9, [64, 168, 64], [1, 0.5, 1]),
            (7, [151, 36, 36], [0, 1, 1]),
        ][i]:
            raise ValueError("wrong games for fixed annotations")
        packs.append(entry)
        if count:
            print(STUDIES[i][0], count, stress(entry, r["case"], count), flush=True)
    page = render(
        packs,
        studies=STUDIES,
        title="炸弹还要再走一步吗？",
        number=125,
        labels=("124", "都换", "仅暂缓后"),
        footer="离线搜索复盘。124 是对照组。“都换”在首次符合条件时改走别的棋子。“仅暂缓后”还要求上一回合刚决定延后炸子。对手均为带搜索的 061。",
    )
    with output.open("x") as f:
        f.write(page)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("original", "changes", "pairs", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=128)
    run(**vars(p.parse_args()))
