"""Replay the two policies and four fixed policies with the enemy hidden."""

import argparse
from pathlib import Path

from junqi.envs.game import private_setup
from scripts import timing_study as study
from scripts import value_report as ev

LABELS = (*study.LABELS[:4], "长期价值", "谨慎否决")
FOOTER = (
    "同一开局的机器对照。快速棋只列谨慎否决改变两次回防版选择的对局。前四项依次为不干预、只回防第一次、只回防第二次、两次都回防。"
    "长期价值先从完整棋局学习，再用成对的分支训练。谨慎否决使用同一模型，仅在估计回防会少得超过 0.1 分时放弃回防。"
    "预估分数按胜 1、和 0.5、负 0 计算，假设此后不再主动回防。"
    "长期价值版在右侧数值更高时回防，之后若再有机会会重新判断。自救练习中的工兵来自一种相容的假想布局。"
)
report = ev.report


def item(job, row, models):
    g, i, version, r = job
    h, first = r["events"], r["first"]
    own = private_setup(r["board"], 0)
    actor = report.search.pe.controller(version).actor
    c = report.verify_node(actor, own, first, h, row["nodes"][""])
    t = len(c.root.history)
    pred = ev.estimates(job, row, models)
    chosen = ev.select(pred, "tuned")
    veto = ev.select(pred, "veto")
    lines = []
    for key in (*study.KEYS, chosen, veto):
        text = ev.data.path(h, row, key)
        score = ev.data.outcome(row, key)
        if text[:t] != h[:t] or score != report.arena.result(r["board"], first, text):
            raise ValueError("bad display")
        lines.append({"moves": text, "score": score})

    def name(m):
        return (
            f"{study.NAMES[c.root.board[m[0]]]} {study.cell(m[0])} → {study.cell(m[1])}"
        )

    def summary(k):
        q, d = pred[k]["tuned"]
        return f"第 {row['nodes'][k]['at'] + 1} 手 {q:.3f} / {d:.3f}"

    turns = [summary("")]
    if chosen[0] in pred:
        turns.append(summary(chosen[0]))
    if chosen[0] != veto[0] and veto[0] in pred:
        turns.append("另一条线" + summary(veto[0]))
    note = f"原着{name(c.old)}。回防改走{name(c.move)}。"
    label = f"{g} · 第 {i} 局 · 第 {t + 1} 手"
    chosen_label = LABELS[study.KEYS.index(chosen)]
    other_label = LABELS[study.KEYS.index(veto)]
    text = f"长期价值预估（原着 / 回防）{'，'.join(turns)}。选择「{chosen_label}」，谨慎否决选择「{other_label}」。"
    scores = [p["score"] for p in lines]
    order = (
        {"137": 0, "快速棋": 1}.get(g, 2),
        -abs(scores[4] - scores[5]),
        -abs(scores[4] - scores[3]),
        -abs(scores[4] - scores[0]),
        g,
        i,
    )
    return (
        order,
        (i, 0, label, note, text),
        {"at": t, "own": own[30:], "games": lines, "examples": study.exercises(c)},
    )


def quick_items(fast, models):
    for job, row in report.quick(*fast, *ev.samples.TEST):
        if not row["nodes"]:
            continue
        pred = ev.estimates(job, row, models)
        both = "11" if "1" in row["nodes"] else "10"
        if ev.select(pred, "veto") != both:
            _, i, version, r = job
            yield item(("快速棋", i + 1, version, r), row, models)


def run(output, weights, runs, known, held, prior, fast):
    report.arena.search.setup()
    models = {"tuned": ev.train.policy(weights)}
    sets = [([("137", held[0])], held[1], False)]
    if prior:
        sets.append(([("136", prior[0])], prior[1], False))
    if known:
        if not runs:
            raise ValueError("need known games")
        sets.append((runs, known, True))
    items = list(quick_items(fast, models)) if fast else []
    for games, source, subset in sets:
        for job, row in report.strong(games, source, subset):
            if row["nodes"]:
                items.append(item(job, row, models))
    text = study.page(
        items, number=137, title="回防会错过什么？", labels=LABELS, footer=FOOTER
    )
    with output.open("x") as f:
        f.write(text)
    print("games", len(items))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--held", nargs=2, type=Path, required=True)
    p.add_argument("--fast", nargs=2, type=Path)
    p.add_argument("--prior", nargs=2, type=Path)
    p.add_argument("--known", type=Path)
    p.add_argument("--run", dest="runs", nargs=2, action="append")
    run(**vars(p.parse_args()))
