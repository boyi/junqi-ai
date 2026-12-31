"""Four paired continuations and a separate, playable engineer counterattack."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup, reconstruct
from scripts import partition_study as study
from scripts import rail_check as check
from scripts import rail_report as report
from scripts.continuation_study import NAMES, cell
from scripts.rail_eval import pe, rail


def exercises(c):
    examples = []
    for s in c.signals:
        b = check.sample(c.root, s.source)
        lines, path = check.demonstrate(c.root, c.old, s.source, b)
        if len({p[:2] for p in lines}) != 1:
            raise ValueError("different observations")
        label = f"{cell(s.source)} 是工兵 · 绕行 {len(path) - 1} 段"
        examples.append({"label": label, "lines": lines})
    return examples


def item(job):
    (g, i, version, r), row = job
    moves = row["trials"]
    if not moves:
        return
    t = min(d["at"] for d in moves.values())
    own = private_setup(r["board"], 0)
    h = r["events"][:t]
    v = reconstruct(own, 0, r["first"], h)
    c = rail.propose(pe.controller(version).actor, v, tuple(r["events"][t][1:3]))
    games = []
    for mode in ("base", "stage", "wide", "joint"):
        d = moves.get(mode)
        line = report.verify.path(r, d)
        if line[:t] != h or (d and d["at"] == t and tuple(line[t][1:3]) != c.move):
            raise ValueError("different prefix or move")
        score = report.verify.score(r, line)
        if score != (d["score"] if d else r["score"]):
            raise ValueError("wrong ending")
        games.append({"moves": line, "score": score})

    def action(m):
        return f"{NAMES[v.board[m[0]]]} {cell(m[0])} → {cell(m[1])}"

    flag = v.board.index(12)
    s = c.signals[0]
    k = cell(s.source)
    _, a, b, *_ = v.history[-1]
    context = {
        "arrival": f"对方刚从 {cell(a)} 走到 {k}",
        "rear": f"对方 {cell(a)} → {cell(b)} 打开了后方通路",
        "front": f"对方 {cell(a)} → {cell(b)} 在我方半场让路",
    }[s.kind]
    note = f"{context}。原着{action(c.old)}，备选{action(c.move)}。"
    examples = exercises(c)
    text = f"若 {k} 是工兵，原着后它可直达 {cell(flag - 5)}。此时我方 {len(examples[0]['lines'])} 种应手都挡不住它下一手夺旗。"
    if not c.accept("joint"):
        text += "主版在这一步沿用原着。"
    elif games[3]["score"] < games[0]["score"]:
        text += "这次回防后整局得分下降。"
    title = f"{g} · 第 {i} 局 · 第 {t + 1} 手"
    priority = (
        {("132", 5): 0, ("134", 52): 1}.get((g, i), 2),
        -abs(games[3]["score"] - games[0]["score"]),
        g,
        i,
    )
    return (
        priority,
        (i, 0, title, note, text),
        {"own": own[30:], "at": t, "games": games, "examples": examples},
    )


def page(items):
    return study.page(
        items,
        title="工兵能一路绕到旗前吗？",
        number=134,
        labels=("原版", "只看落点", "两侧让路", "主版封路"),
        footer="机器对照。只看落点版关注刚走到进攻点的暗子。主版还检查对方在其半场让出的通路，两侧让路版再放宽到我方半场。四版共用同一原阵，显示最早的分歧。自救练习另用符合公开历史的假想阵，按橙色路线演示工兵攻击，不能据此判断实战暗子。",
    )


def run(runs, source, output):
    pe.arena.search.setup()
    items = list(filter(None, map(item, report.games(runs, source))))
    if not items:
        raise ValueError("no changed games")
    with output.open("x") as f:
        f.write(page(items))
    print(
        len(items),
        "games",
        sum(len(e["lines"]) for _, _, x in items for e in x["examples"]),
        "replies",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    pe.ev.inputs(p)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
