"""Ask for a blind choice, then compare three complete referee-checked lines."""

import argparse
import json
from dataclasses import asdict
from itertools import chain
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from junqi.search import checked_entry
from scripts import officer_search as search
from scripts.assault_study import render
from scripts.entry_study import exercise, records

ev = search.ev

NOTES = {
    (
        "137",
        62,
    ): "先走 J3 → J2，可以接住对方从 F3 打到 K2 的一手。随后工兵由 G2 排雷，师长还在 C2，能接力夺旗。",
    (
        "139b",
        63,
    ): "旅长先退入 C2 行营。对方走开后，旅长从 C2 打入 B2，再夺 A2 军旗。原局从 B3 直接撞 A3，旅长没有回来。",
    (
        "144",
        31,
    ): "改走 B4 后照样被吃，但对方从 B1 赶来回吃，没能像原局那样立刻从 B1 进到 K1。注意两局的先后手差异。",
    (
        "137",
        121,
    ): "改走 D1 兑子，这盘由负转和。但放开搜索预算后，原着同样能守三轮。这个例子说明为什么遇到超时要保留判断。",
}


def pack(job, row):
    g, i, r, arc = job
    h, y = ev.baseline(r, arc)
    b, first = r["board"], r["first"]
    own = private_setup(b, 0)
    t = row["at"]
    v = reconstruct(own, 0, first, h[:t])
    q = search.policy.propose(ev.web.player, v, tuple(h[t][1:3]))
    if (
        not g.isalnum()
        or not q
        or json.loads(json.dumps(asdict(q))) != row["offer"]
        or row["control"] != h[t:]
        or y != row["base"]
        or ev.arena.result(b, first, h) != y
    ):
        raise ValueError("incorrect control")
    lines = [{"moves": h, "score": y}]
    for arm, key in (("cover", "score"), ("single", "once")):
        line = h[:t] + row[arm]
        if tuple(line[t][1:3]) != q.move or ev.arena.result(b, first, line) != row[key]:
            raise ValueError("incorrect continuation")
        lines.append({"moves": line, "score": row[key]})
    status = checked_entry.verdict(v, q)
    decision = (
        f"改走能守 {q.depth} 轮，原着未通过同样的检查。"
        if status is False
        else "原着在预算内未判明，谨慎版保留原着。这里也展示改走的结果。"
    )
    answer = "若攻入，对方无法立即回吃。"
    if q.replies:
        answer = f"若攻入，对方有 {q.replies} 种可见的回吃结果。"
        answer += (
            f"其中 {q.proved} 种已找到后续必胜走法。"
            if q.proved
            else "回吃后暂未找到必胜走法。"
        )
    name = f"{g} 批第 {i} 局 · 第 {t + 1} 手"
    note = f"模型估计原着目标格有雷的概率为 {q.mine:.0%}。{answer}{decision}"
    key = g, i
    explanation = NOTES.get(key, "对照双方的下一手，看看谁能先威胁军旗。")
    priority = list(NOTES).index(key) if key in NOTES else 10 + (y == row["score"])
    return (
        priority,
        (name, note, explanation),
        {"at": t, "own": own[30:], "games": lines},
    )


def run(output, archive, runs, source):
    ev.web.setup()
    items = []
    rows = chain.from_iterable(records(path) for path in source)
    for job, row in zip(ev.data.jobs(archive, runs), rows, strict=True):
        if job[:2] != (row["group"], row["game"]):
            raise ValueError("different game")
        if "at" in row:
            items.append(pack(job, row))
    if not items:
        raise ValueError("empty study")
    items.sort(key=lambda x: x[0])
    page = render(
        [x[2] for x in items],
        studies=[(i, 0, *x[1]) for i, x in enumerate(items, 1)],
        title="先攻旗，还是先防守？",
        number=144,
        labels=("140 进攻", "连续防守", "只改一手"),
        footer="离线机器对局，对手使用带搜索的 061。连续防守最多维持三轮，只改一手随即交还 140。守住指通过公开信息下的有限轮次检查。胜一分，和半分，负零分。结果只适用于这次续弈。",
    )
    with output.open("x") as f:
        f.write(exercise(page, defence=True))
    print(len(items), "comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    search.inputs(parser)
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    run(**vars(parser.parse_args()))
