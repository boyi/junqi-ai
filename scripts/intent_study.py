"""Playable public continuations with paired explanations for the previous move."""

import argparse
import json
from pathlib import Path

import torch

from scripts import intent_value as value
from scripts import rail_study
from scripts.continuation_study import NAMES, cell

ev = value.ev
report = value.report


def item(job, models):
    (g, i, version, r), row = job
    trials = row["trials"]
    if "wide" not in trials:
        return
    t = trials["wide"]["at"]
    actor = ev.pe.controller(version).actor
    own = ev.private_setup(r["board"], 0)
    h = r["events"][:t]
    offer = next(x for x in row["offers"] if x["at"] == t)
    x, z = value.inputs(actor, own, r["first"], r["events"], offer)
    v = value.reconstruct(own, 0, r["first"], h)
    c = ev.rail_eval.rail.propose(actor, v, tuple(offer["old"]))
    delta = models["behavior"].delta(x + z)
    local = models["local"].delta(x)
    selected = trials["wide"] if delta > 0 else None
    lines = []
    for branch in (None, selected, trials["wide"], trials.get("search")):
        events = report.verify.path(r, branch)
        score = report.verify.score(r, events)
        if (
            events[:t] != h
            or score != (branch["score"] if branch else r["score"])
            or (branch and branch["at"] == t and tuple(events[t][1:3]) != c.move)
        ):
            raise ValueError("misaligned continuation")
        lines.append({"moves": events, "score": score})

    def move(m):
        return f"{NAMES[v.board[m[0]]]} {cell(m[0])} → {cell(m[1])}"

    reads = [ev.intent.Reading(**q) for q in offer["readings"]]
    src, dst = h[-1][1:3]
    note = (
        f"对方刚走 {cell(src)} → {cell(dst)}。原着{move(c.old)}，回防{move(c.move)}。"
    )
    trials_text = []
    for d in reads:
        a, b = d.search
        trials_text.append(
            f"{cell(d.source)} 为工兵时复现 {a}/8 次，换成其他军衔后 {b}/8 次。"
        )
    summary = (
        "".join(trials_text)
        + f"回防预计分差，局面模型 {local:+.2f}，加入对方选择后 {delta:+.2f}。"
    )
    group = f"{g} · 第 {i} 局 · 第 {t + 1} 手"
    priority = (
        {("135", 113): -1, ("132", 5): 0, ("132", 47): 1, ("132", 71): 2}.get(
            (g, i), 3 if g == "135" else 4
        ),
        -abs(lines[0]["score"] - lines[2]["score"]),
        g,
        i,
    )
    return (
        priority,
        (i, 0, group, note, summary),
        {"at": t, "own": own[30:], "games": lines, "examples": rail_study.exercises(c)},
    )


@torch.no_grad()
def run(runs, source, fit, output):
    ev.arena.search.setup()
    models = {
        k: value.gain.Value(**d)
        for k, d in json.loads(fit.read_text())["models"].items()
    }
    rows = [item(j, models) for j in ev.report.games(runs, source)]
    items = list(filter(None, rows))
    html = rail_study.study.page(
        items,
        title="这一步是在给工兵开路吗？",
        number=135,
        labels=("原版", "收益估计", "直接回防", "搜索证据"),
        footer="机器对照。固定可见战史，在八对相容阵里让对手重选上一手。复现差达到两次才按搜索证据回防，放弃时可以等下一次。收益估计只在第一次机会比较分差，包含对手选择，正值回防。数值是预测，不是胜率。自救练习另用假想工兵，不能据此断定实战身份。",
    )
    with output.open("x") as f:
        f.write(html)
    print(
        len(items),
        "games",
        sum(len(e["lines"]) for _, _, q in items for e in q["examples"]),
        "replies",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    ev.pe.ev.inputs(p)
    for name in ("source", "fit", "output"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
